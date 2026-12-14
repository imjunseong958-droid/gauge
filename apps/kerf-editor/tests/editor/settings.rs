//! The Settings window: its pages, providers and keys as it shows them.

use kerf_bridge::event::ListedModel;
use kerf_editor::settings::{
    cursor_imports, generation_opener, mcp_server_config, model_summary, read_failure,
    releases_url, validate_mcp_config, McpClient,
};
use proptest::prelude::*;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------- Settings ▸ Generation

#[test]
fn the_generation_file_opens_itself_and_a_missing_one_its_folder() {
    let file = Path::new("/home/me/.kerf/generation.json");
    assert_eq!(
        generation_opener(file, true),
        ("Open generation.json", file.to_path_buf())
    );
    assert_eq!(
        generation_opener(file, false),
        ("Open Its Folder", PathBuf::from("/home/me/.kerf"))
    );
}

proptest! {
    #[test]
    fn what_the_generation_button_opens_is_the_file_or_the_folder_it_goes_in(
        parts in proptest::collection::vec("[a-z0-9_]{1,8}", 1..5),
        exists in proptest::bool::ANY,
    ) {
        let folder: PathBuf = std::iter::once("/".to_owned()).chain(parts).collect();
        let file = folder.join("generation.json");
        let (words, opened) = generation_opener(&file, exists);
        if exists {
            prop_assert_eq!(words, "Open generation.json");
            prop_assert_eq!(opened, file);
        } else {
            prop_assert_eq!(words, "Open Its Folder");
            prop_assert_eq!(opened.join("generation.json"), file);
        }
    }
}

// ---------------------------------------------------------------- Settings ▸ MCP

#[test]
fn both_cursor_files_are_offered_whether_there_or_not() {
    let scratch = tempdir("cursor-both");
    let project = scratch.join("film");
    let home = scratch.join("home");
    // The project's file is there and the home one is not: both are still
    // offered, so the home one can be loaded while the project has one.
    std::fs::create_dir_all(project.join(".cursor")).unwrap();
    std::fs::write(project.join(".cursor/mcp.json"), "{\"mcpServers\": {}}").unwrap();
    let imports = cursor_imports(&project, Some(&home));
    assert_eq!(
        imports,
        vec![
            (
                "Load from Project's Cursor",
                project.join(".cursor/mcp.json")
            ),
            ("Load from Home Cursor", home.join(".cursor/mcp.json")),
        ]
    );
    // Neither there: the same two.
    let bare = scratch.join("bare");
    assert_eq!(cursor_imports(&bare, Some(&home)).len(), 2);
    // No home folder known: only the project's.
    assert_eq!(
        cursor_imports(&project, None),
        vec![(
            "Load from Project's Cursor",
            project.join(".cursor/mcp.json")
        )]
    );
    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn a_cursor_file_that_does_not_read_says_where_and_why() {
    let scratch = tempdir("cursor-unread");
    let missing = scratch.join(".cursor/mcp.json");
    let error = std::fs::read_to_string(&missing).unwrap_err();
    let said = read_failure("~/.cursor/mcp.json", &error);
    assert!(
        said.starts_with("Could not read ~/.cursor/mcp.json: "),
        "{said}"
    );
    // The system's words, without its number, which tells the person nothing.
    assert!(!said.contains("os error"), "{said}");
    assert!(said.len() > "Could not read ~/.cursor/mcp.json: ".len());
    // A folder where the file should be does not read either.
    std::fs::create_dir_all(&missing).unwrap();
    let error = std::fs::read_to_string(&missing).unwrap_err();
    let said = read_failure("x", &error);
    assert!(said.starts_with("Could not read x: "), "{said}");
    assert!(!said.contains("os error"), "{said}");
    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn an_error_without_a_number_is_said_whole() {
    let error = std::io::Error::other("permission withheld");
    assert_eq!(
        read_failure("p", &error),
        "Could not read p: permission withheld"
    );
}

// ---------------------------------------------------------------- About

proptest! {
    #[test]
    fn the_releases_page_is_the_repositorys_own(
        owner in "[a-z0-9-]{1,12}", name in "[a-z0-9-]{1,12}", slashes in 0usize..3,
    ) {
        let repository = format!("https://github.com/{owner}/{name}{}", "/".repeat(slashes));
        let url = releases_url(&repository);
        prop_assert_eq!(url, format!("https://github.com/{owner}/{name}/releases"));
    }
}

/// A folder of its own under the system's temporary folder.
fn tempdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "kerf-dialogs-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|time| time.as_nanos())
            .unwrap_or_default()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn mcp_servers_are_checked_as_kerf_chat_needs_them() {
    assert_eq!(validate_mcp_config("{\"mcpServers\": {}}"), Ok(()));
    let good = r#"{"mcpServers": {
        "fs": {"command": "npx", "args": ["-y", "fs"], "env": {"ROOT": "/"}, "tools": null},
        "video": {"url": "https://mcp.example.com/v1", "headers": {"Authorization": "Bearer k"}, "tools": ["gen"]}
    }}"#;
    assert_eq!(validate_mcp_config(good), Ok(()));
    let said = |text: &str| validate_mcp_config(text).unwrap_err();
    assert!(said("{").starts_with("Invalid JSON"));
    assert_eq!(said("[]"), "The JSON root must be an object.");
    assert_eq!(said("{}"), "mcpServers must be an object.");
    assert_eq!(
        said(r#"{"mcpServers": {"a": 1}}"#),
        "Each server must be an object."
    );
    assert_eq!(
        said(r#"{"mcpServers": {"a": {}}}"#),
        "Each server needs either a local command or an http(s) url."
    );
    assert_eq!(
        said(r#"{"mcpServers": {"a": {"command": "x", "url": "https://x"}}}"#),
        "A server cannot set both command and url."
    );
    assert_eq!(
        said(r#"{"mcpServers": {"a": {"url": "ftp://x"}}}"#),
        "url must start with http:// or https://."
    );
    assert_eq!(
        said(r#"{"mcpServers": {"a": {"command": "x", "args": "-y"}}}"#),
        "args must be an array of strings."
    );
    assert_eq!(
        said(r#"{"mcpServers": {"a": {"command": "x", "tools": [1]}}}"#),
        "tools must contain only strings."
    );
    assert_eq!(
        said(r#"{"mcpServers": {"a": {"command": "x", "env": {"A": 1}}}}"#),
        "env must contain only string values."
    );
    assert_eq!(
        said(r#"{"mcpServers": {"a": {"url": "https://x", "headers": {"Authorization": 1}}}}"#),
        "headers must contain only string values."
    );
}

#[test]
fn kerfs_own_mcp_config_is_ready_to_paste_in_each_client() {
    let args = vec!["--dir".to_owned(), "/films/Atlas \"Cut\"".to_owned()];
    for client in [McpClient::Cursor, McpClient::Claude] {
        let config: Value =
            serde_json::from_str(&mcp_server_config(client, "/bin/kerf-mcp", &args)).unwrap();
        assert_eq!(config["mcpServers"]["kerf"]["command"], "/bin/kerf-mcp");
        assert_eq!(config["mcpServers"]["kerf"]["args"], json!(args));
        assert_eq!(
            validate_mcp_config(&config.to_string()),
            Ok(()),
            "Kerf chat could take it too"
        );
    }
    let codex = mcp_server_config(McpClient::Codex, "/bin/kerf-mcp", &args);
    assert_eq!(
        codex,
        "[mcp_servers.kerf]\ncommand = \"/bin/kerf-mcp\"\nargs = [\"--dir\", \"/films/Atlas \\\"Cut\\\"\"]"
    );
}

#[test]
fn a_model_is_said_in_a_line() {
    let model = ListedModel {
        name: "wan".into(),
        size: Some("832x480".into()),
        rate: Some(16.0),
        seconds: Some(5.0),
        reads: Some(vec!["guide".into(), "ref".into()]),
        ..ListedModel::default()
    };
    assert_eq!(
        model_summary(&model),
        "832x480 · 16 fps · up to 5 s · reads guide, ref"
    );
    let rate = ListedModel {
        rate: Some(23.976),
        ..ListedModel::default()
    };
    assert_eq!(model_summary(&rate), "23.976 fps");
    let bare = ListedModel {
        name: "x".into(),
        ..ListedModel::default()
    };
    assert_eq!(model_summary(&bare), "says nothing of what it takes");
}

#[test]
fn update_banner_stays_quiet_during_background_prefetch_and_surfaces_when_ready() {
    use kerf_bridge::{DownloadedUpdate, InstallKind, UpdateCheck, UpdateRelease};
    use kerf_editor::session::{update_banner, UpdateStatus};

    let release = UpdateRelease {
        check: UpdateCheck {
            current: "0.1.7".into(),
            latest: Some("0.1.8".into()),
            newer: true,
            url: Some("https://example.com/v0.1.8".into()),
        },
        assets: Vec::new(),
    };
    let downloaded = DownloadedUpdate {
        version: "0.1.8".into(),
        install: InstallKind::LinuxPortable {
            dir: PathBuf::from("/tmp/kerf"),
        },
        archive_path: PathBuf::from("/tmp/cache/Industrial-Kerf-0.1.8-linux-x64.tar.xz"),
        asset_name: "Industrial-Kerf-0.1.8-linux-x64.tar.xz".into(),
        sha256: "a".repeat(64),
    };

    // Idle / checking / up to date / silent background prefetch / dev build stay hidden.
    assert!(update_banner(&UpdateStatus::Idle).is_none());
    assert!(update_banner(&UpdateStatus::Checking).is_none());
    assert!(update_banner(&UpdateStatus::UpToDate {
        current: "0.1.7".into(),
    })
    .is_none());
    assert!(update_banner(&UpdateStatus::Downloading {
        release: release.clone(),
        version: "0.1.8".into(),
        downloaded: 50,
        total: Some(100),
        user_initiated: false,
    })
    .is_none());
    assert!(update_banner(&UpdateStatus::Available {
        release: release.clone(),
        version: "0.1.8".into(),
        can_self_update: false,
        dismissed: false,
    })
    .is_none());

    // Once verified on disk, the bottom UI shows a single Restart to update button.
    let ready = update_banner(&UpdateStatus::Ready {
        downloaded: downloaded.clone(),
        release: release.clone(),
        version: "0.1.8".into(),
        dismissed: false,
    })
    .expect("ready update surfaces banner");
    assert_eq!(ready.label, "Restart to update 0.1.8");
    assert!(ready.ready);
    assert!(!ready.busy);
    assert!(ready.can_dismiss);

    // Dismissing hides the bottom button for that version.
    assert!(update_banner(&UpdateStatus::Ready {
        downloaded: downloaded.clone(),
        release: release.clone(),
        version: "0.1.8".into(),
        dismissed: true,
    })
    .is_none());

    // Installing shows non-dismissible busy progress.
    let installing = update_banner(&UpdateStatus::Installing {
        downloaded,
        release,
        version: "0.1.8".into(),
    })
    .expect("installing surfaces banner");
    assert!(installing.busy);
    assert!(!installing.can_dismiss);

    // Background check errors stay quiet; user-triggered install errors offer retry.
    assert!(update_banner(&UpdateStatus::Failed {
        version: None,
        message: "offline".into(),
        release: None,
        downloaded: None,
        can_self_update: false,
        from_install: false,
    })
    .is_none());
    let failed = update_banner(&UpdateStatus::Failed {
        version: Some("0.1.8".into()),
        message: "disk full".into(),
        release: None,
        downloaded: None,
        can_self_update: true,
        from_install: true,
    })
    .expect("install failure surfaces retry banner");
    assert!(failed.error);
    assert!(failed.tooltip.contains("disk full"));
}
