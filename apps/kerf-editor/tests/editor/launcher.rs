//! The launcher: new projects and recent projects.

use kerf_editor::folders::needs_start;
use kerf_editor::launcher::{
    details_problem, launcher_escape, untitled_plan, LauncherEscape, Plan,
};
use kerf_editor::prefs::Prefs;
use kerf_editor::workspace::folder_media;
use proptest::prelude::*;
use serde_json::json;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------- the launcher

#[test]
fn esc_gives_a_launcher_opened_from_an_editor_back() {
    use LauncherEscape::*;
    // A form open goes first, wherever the launcher came from.
    assert_eq!(launcher_escape(true, false, true), PutFormAway);
    assert_eq!(launcher_escape(true, false, false), PutFormAway);
    // A form whose task runs stays.
    assert_eq!(launcher_escape(true, true, true), Nothing);
    // No form: from an editor, it is given up; the first-run one stays.
    assert_eq!(launcher_escape(false, false, true), GiveBack);
    assert_eq!(launcher_escape(false, true, true), GiveBack);
    assert_eq!(launcher_escape(false, false, false), Nothing);
    assert_eq!(launcher_escape(false, true, false), Nothing);
}

proptest! {
    #[test]
    fn the_launcher_the_editor_starts_with_is_never_given_up(
        form in proptest::bool::ANY, busy in proptest::bool::ANY,
    ) {
        prop_assert_ne!(launcher_escape(form, busy, false), LauncherEscape::GiveBack);
    }
}

#[test]
fn create_says_why_it_cannot_make_the_project_yet() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(root.path().join("Taken")).unwrap();
    std::fs::write(root.path().join("Taken/project.kerf"), "kerf 1\n").unwrap();
    let at = root.path();
    assert_eq!(
        details_problem("  ", at).as_deref(),
        Some("Name the project")
    );
    assert_eq!(
        details_problem("Film", Path::new("")).as_deref(),
        Some("Choose where to save the project")
    );
    assert!(details_problem("Film", Path::new("Videos/Kerf"))
        .unwrap()
        .starts_with("Choose a full location, such as "));
    assert_eq!(
        details_problem("Taken", at).as_deref(),
        Some("“Taken” is already in that location; choose another name")
    );
    assert_eq!(details_problem("Film", at), None);
    // An empty folder of that name is no obstacle.
    std::fs::create_dir_all(at.join("Empty")).unwrap();
    assert_eq!(details_problem("Empty", at), None);
}

#[test]
fn the_create_task_carries_format_rate_and_kerfd() {
    let base = Plan {
        name: " Film ".into(),
        location: PathBuf::from("/v/Kerf"),
        template: "vertical".into(),
        rate: "25".into(),
        ..Plan::default()
    };
    let plain = base.request();
    assert_eq!(
        plain,
        json!({"type": "create", "name": "Film", "location": "/v/Kerf",
            "template": "vertical", "rate": "25", "git": false})
    );
    // A kerfd named by its path is passed on; a bare name is looked up as
    // the bridge would.
    let kerfd = Plan {
        kerfd: Some(PathBuf::from("/opt/kerf/kerfd")),
        ..base.clone()
    }
    .request();
    assert_eq!(kerfd["kerfd"], "/opt/kerf/kerfd");
    let bare = Plan {
        kerfd: Some(PathBuf::from("kerfd")),
        ..base
    }
    .request();
    assert!(bare.get("kerfd").is_none());
}

#[test]
fn with_no_project_to_open_the_editor_plans_the_first_free_untitled() {
    let root = tempfile::tempdir().unwrap();
    let last = root.path().join("Last film");
    std::fs::create_dir_all(&last).unwrap();
    let mut prefs = Prefs {
        recent: vec![last],
        ..Prefs::default()
    };
    // Beside the last project opened, in the standard format at 30.
    let plan = untitled_plan(&prefs, None);
    assert_eq!(
        plan,
        Plan {
            name: "Untitled".into(),
            location: root.path().to_path_buf(),
            template: "standard".into(),
            rate: "30".into(),
            kerfd: None,
        }
    );
    assert_eq!(details_problem(&plan.name, &plan.location), None);
    // An Untitled with something in it is left as it is, and the format
    // and rate last chosen are kept; a rate no project can have is not.
    std::fs::create_dir_all(root.path().join("Untitled/media")).unwrap();
    prefs.launcher_format = "vertical".into();
    prefs.launcher_rate = "25".into();
    let plan = untitled_plan(&prefs, Some(PathBuf::from("/opt/kerf/kerfd")));
    assert_eq!(plan.name, "Untitled 2");
    assert_eq!(
        (plan.template.as_str(), plan.rate.as_str()),
        ("vertical", "25")
    );
    assert_eq!(plan.kerfd, Some(PathBuf::from("/opt/kerf/kerfd")));
    prefs.launcher_rate = "17".into();
    assert_eq!(untitled_plan(&prefs, None).rate, "30");
}

#[cfg(unix)]
#[test]
fn a_name_that_is_not_utf8_is_refused_not_sent() {
    use kerf_editor::launcher::path_refusal;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let odd = PathBuf::from(OsStr::from_bytes(b"/m/a\xff.mov"));
    assert_eq!(
        path_refusal(&odd).as_deref(),
        Some("Kerf cannot use “/m/a\u{FFFD}.mov”: its name is not UTF-8")
    );
    // The create task does not stop the editor over one: it names it as
    // near as text can.
    let request = Plan {
        name: "Film".into(),
        location: odd.clone(),
        kerfd: Some(odd),
        ..Plan::default()
    }
    .request();
    assert_eq!(request["location"], "/m/a\u{FFFD}.mov");
    assert_eq!(request["kerfd"], "/m/a\u{FFFD}.mov");
}

#[test]
fn a_folder_without_project_kerf_starts_with_its_media() {
    let folder = tempfile::tempdir().unwrap();
    for name in ["b.MOV", "a.mp4", "notes.txt", "song.wav"] {
        std::fs::write(folder.path().join(name), b"").unwrap();
    }
    std::fs::create_dir(folder.path().join("clips.mp4")).unwrap();
    assert!(needs_start(folder.path()));
    let names: Vec<String> = folder_media(folder.path())
        .iter()
        .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, ["a.mp4", "b.MOV", "song.wav"]);

    std::fs::write(folder.path().join("project.kerf"), "kerf 1\n").unwrap();
    assert!(!needs_start(folder.path()));
}
