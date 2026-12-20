//! The launcher: new projects and recent projects.

use kerf_editor::folders::{
    chat_folder, chat_folder_name, chat_of, chat_went, chats, forget_chat, move_folder,
    needs_start, start_chat, waiting_entry, UNTITLED,
};
use kerf_editor::launcher::{
    chat_plan, details_problem, launcher_escape, untitled_plan, LauncherEscape, Plan,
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

// ---------------------------------------------------------------- a chat's folder

#[test]
fn a_chat_waits_beside_the_settings_until_it_has_a_folder_of_its_own() {
    let settings = tempfile::tempdir().unwrap();
    let home = settings.path().join("chats");
    let projects = settings.path().join("projects");

    // Started, it has a place in the home and no folder among the projects.
    let started = start_chat(&home, "c1").unwrap();
    assert_eq!(started, home.join("c1"));
    // An entry whose project is not made yet is no chat to list.
    assert!(chats(&home).is_empty());
    let place = started.join(UNTITLED);
    std::fs::create_dir(&place).unwrap();
    assert!(!projects.exists());
    let entry = waiting_entry(&home, &place).unwrap();
    assert_eq!(entry.file_name().unwrap(), "c1");
    // Another started at the same moment gets an entry of its own.
    let other = start_chat(&home, "c1").unwrap().join(UNTITLED);
    assert_eq!(other, home.join("c1-2").join(UNTITLED));
    std::fs::create_dir(&other).unwrap();
    let all = chats(&home);
    assert_eq!(all.len(), 2);
    assert!(all.iter().all(|chat| chat.waits));

    // A folder merely called Untitled elsewhere is nobody's waiting place.
    let elsewhere = settings.path().join("else").join("x").join(UNTITLED);
    std::fs::create_dir_all(&elsewhere).unwrap();
    assert_eq!(waiting_entry(&home, &elsewhere), None);

    // Once it has made something its place is moved among the projects,
    // whole, and its entry keeps where it went.
    std::fs::write(place.join("project.kerf"), "kerf 1\n").unwrap();
    std::fs::create_dir_all(place.join(".kerf/conversations")).unwrap();
    std::fs::write(place.join(".kerf/conversations/c-1.json"), "{}").unwrap();
    let folder = chat_folder(&projects, "Cafe intro, ten seconds");
    assert_eq!(folder, projects.join("Cafe intro, ten seconds"));
    move_folder(&place, &folder).unwrap();
    chat_went(&entry, &folder).unwrap();
    assert!(!place.exists());
    assert!(folder.join("project.kerf").is_file());
    assert!(folder.join(".kerf/conversations/c-1.json").is_file());
    assert_eq!(waiting_entry(&home, &folder), None);
    let chat = chat_of(&home, &folder).unwrap();
    assert_eq!((chat.entry.clone(), chat.waits), (entry.clone(), false));

    // A folder is never moved over one that is there.
    assert!(move_folder(&other, &folder).is_err());
    assert!(other.is_dir());

    // A chat whose folder was taken away by hand is no longer listed.
    std::fs::rename(&folder, projects.join("moved by hand")).unwrap();
    assert_eq!(chat_of(&home, &folder), None);
    assert_eq!(chats(&home).len(), 1);

    // Forgotten, a waiting chat's place goes with its entry.
    forget_chat(&home.join("c1-2")).unwrap();
    assert!(!other.exists());
    assert!(chats(&home).is_empty());
    // And a home that is not there holds none.
    assert!(chats(&settings.path().join("none")).is_empty());
}

#[test]
fn a_chats_folder_is_named_by_its_title() {
    assert_eq!(chat_folder_name("  Make a 10s intro  "), "Make a 10s intro");
    // What a filesystem refuses in a name is taken out, and a line break.
    assert_eq!(
        chat_folder_name("cut a/b: \"the best\" <take>?\nnow"),
        "cut a b the best take now"
    );
    // A long title keeps its first whole words.
    assert_eq!(
        chat_folder_name("Trim the head by half a second so the title lands on the beat"),
        "Trim the head by half a second so the title"
    );
    // One word longer than a name is cut.
    assert_eq!(chat_folder_name(&"x".repeat(80)).chars().count(), 48);
    // Nothing left of it: Untitled.
    for title in ["", "   ", "...", "/:\\", "\n"] {
        assert_eq!(chat_folder_name(title), UNTITLED, "{title:?}");
    }

    // A name taken in the location gets a number.
    let location = tempfile::tempdir().unwrap();
    assert_eq!(
        chat_folder(location.path(), "Reel"),
        location.path().join("Reel")
    );
    std::fs::create_dir(location.path().join("Reel")).unwrap();
    assert_eq!(
        chat_folder(location.path(), "Reel"),
        location.path().join("Reel 2")
    );
    std::fs::write(location.path().join("Reel 2"), b"").unwrap();
    assert_eq!(
        chat_folder(location.path(), "Reel"),
        location.path().join("Reel 3")
    );
}

#[test]
fn a_new_chat_is_planned_in_its_entry_not_among_the_projects() {
    let settings = tempfile::tempdir().unwrap();
    let last = settings.path().join("projects").join("trailer");
    std::fs::create_dir_all(&last).unwrap();
    let prefs = Prefs {
        recent: vec![last],
        launcher_format: "vertical".into(),
        launcher_rate: "25".into(),
        ..Prefs::default()
    };
    let entry = start_chat(&settings.path().join("chats"), "c7").unwrap();
    // Untitled, in the entry, in the format and rate last chosen: where
    // the last project was opened has no say.
    let plan = chat_plan(&prefs, entry.clone(), None);
    assert_eq!(
        plan,
        Plan {
            name: UNTITLED.into(),
            location: entry.clone(),
            template: "vertical".into(),
            rate: "25".into(),
            kerfd: None,
        }
    );
    assert_eq!(details_problem(&plan.name, &plan.location), None);
    // The project it makes is the place the chat waits in.
    let place = entry.join(&plan.name);
    std::fs::create_dir(&place).unwrap();
    assert_eq!(
        waiting_entry(&settings.path().join("chats"), &place),
        Some(entry)
    );
}

proptest! {
    #[test]
    fn a_chats_folder_name_is_one_a_filesystem_takes(title in "\\PC{0,120}") {
        let name = chat_folder_name(&title);
        prop_assert!(!name.is_empty());
        prop_assert!(name.chars().count() <= 48);
        let refused = name.chars().any(|c| {
            c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
        });
        prop_assert!(!refused);
        prop_assert!(!name.starts_with(['.', ' ']) && !name.ends_with(['.', ' ']));
    }
}
