//! `gauge worker`: the commands a script asks for one after another, answered by one process.
//!
//! Starting `gauge` costs more than most of what the Python SDK asks of it, so the SDK starts
//! one worker and writes it a line for each command: `{"args": [...], "cwd": "..."}`, with
//! `"stdin": "..."` where the command reads its input (`check -`, `edit --script -`). The
//! worker answers each with a line: `{"code": 0, "stdout": "..."}` as the command run by
//! itself would have printed, `{"code": 1, "stderr": "..."}` with the failure as `--errors
//! json` writes it, or `{"unsupported": true}` for a command it does not run (one that reads
//! an input the request does not give, talks to gauged or takes over the terminal), which the
//! SDK then starts by itself as before.
//!
//! The worker ends when its input does: a script that ends, however it ends, closes it.
//! A command it is in the middle of then is ended as SIGTERM ends it, and one it has read
//! and not begun is not run: who asks keeps the input open until the answer is read.

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use anyhow::Result;
use clap::Parser;
use gauge_tools::GaugeMcpRouter;

use crate::{direct, error_json, open_router, requested_project, Args, Command};

#[derive(Debug, clap::Args)]
pub(crate) struct WorkerArgs {
    /// Serve project-scoped NDJSON RPC on stdin/stdout instead of a socket.
    #[arg(long, conflicts_with = "socket")]
    pub(crate) stdio: bool,
    /// Bind and serve project-scoped NDJSON RPC on a local Unix socket path (or Windows named pipe).
    #[arg(long, value_name = "PATH", conflicts_with = "stdio")]
    pub(crate) socket: Option<PathBuf>,
}

thread_local! {
    /// What the command being answered has said, while a worker answers one.
    static SAID: RefCell<Option<String>> = const { RefCell::new(None) };
}

thread_local! {
    /// What the command being answered is to read as its input, where its request gives one.
    static INPUT: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// The whole of a command's input: what the request a worker is answering gives as `stdin`,
/// or else what is written to this process.
pub(crate) fn input() -> std::io::Result<String> {
    match INPUT.with(|input| input.borrow_mut().take()) {
        Some(given) => Ok(given),
        None => std::io::read_to_string(std::io::stdin()),
    }
}

/// Say a line of a command's output: to the terminal, or to the worker's answer.
pub(crate) fn say(line: &str) {
    let kept = SAID.with(|said| match said.borrow_mut().as_mut() {
        Some(said) => {
            said.push_str(line);
            said.push('\n');
            true
        }
        None => false,
    });
    if !kept {
        println!("{line}");
    }
}

/// `println!`, for a command a worker may answer.
#[macro_export]
macro_rules! say {
    ($($arg:tt)*) => {
        $crate::worker::say(&format!($($arg)*))
    };
}

/// Whether a command is being answered: its input ending then ends the command.
static BUSY: AtomicBool = AtomicBool::new(false);
/// Whether the input has ended: no command is begun after it has.
static GONE: AtomicBool = AtomicBool::new(false);

pub(crate) fn run() -> Result<()> {
    gauge_engine::init_unified_backends();
    struct EnvCleanupGuard;
    impl Drop for EnvCleanupGuard {
        fn drop(&mut self) {
            gauge_tools::worker::cleanup_all_env_sessions();
        }
    }
    let _cleanup_guard = EnvCleanupGuard;
    let (lines, requests) = mpsc::channel::<String>();
    std::thread::Builder::new()
        .name("gauge-worker-input".into())
        .spawn(move || {
            for line in std::io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                if lines.send(line).is_err() {
                    return;
                }
            }
            // The script is gone. Nobody reads the answer to what is being run. Said before
            // it is asked whether a command runs, as the loop says a command runs before
            // it asks this: one of the two sees the other.
            GONE.store(true, Ordering::SeqCst);
            if BUSY.load(Ordering::SeqCst) {
                gauge_engine::process::sidecar::end_as_terminated();
            }
        })?;
    let mut out = std::io::stdout().lock();
    let started_in = std::env::current_dir().ok();
    let mut routers: HashMap<PathBuf, GaugeMcpRouter> = HashMap::new();
    for line in requests {
        if line.trim().is_empty() {
            continue;
        }
        BUSY.store(true, Ordering::SeqCst);
        if GONE.load(Ordering::SeqCst) {
            break;
        }
        // A request that names no folder is of the one the worker was started in.
        if let Some(started_in) = &started_in {
            let _ = std::env::set_current_dir(started_in);
        }
        let answered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            answer_unified(&line, &mut routers)
        }));
        BUSY.store(false, Ordering::SeqCst);
        SAID.with(|said| said.borrow_mut().take());
        INPUT.with(|input| input.borrow_mut().take());
        let Ok((answer, close)) = answered else {
            // What a panic left behind is not to be built on: the script starts another.
            writeln!(
                out,
                "{}",
                serde_json::json!({ "code": 101, "stderr": "gauge panicked" })
            )?;
            out.flush()?;
            std::process::exit(101);
        };
        writeln!(out, "{answer}")?;
        out.flush()?;
        if close {
            break;
        }
    }
    for (_, router) in routers {
        router.finish_renders(true);
        router.finish_makings(true);
    }
    Ok(())
}

/// Install `answer_argv` into `gauge_tools::worker` so both `--socket` and `--stdio` worker
/// servers handle `"cli.exec"` in-process inside the single resident worker.
pub(crate) fn register_cli_exec_handler() {
    let started_in = std::env::current_dir().ok();
    gauge_tools::worker::register_cli_exec_handler(move |params| {
        let answer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| answer_argv(params)));
        SAID.with(|said| said.borrow_mut().take());
        INPUT.with(|input| input.borrow_mut().take());
        if let Some(ref dir) = started_in {
            let _ = std::env::set_current_dir(dir);
        }
        match answer {
            Ok(val) => val,
            Err(_) => serde_json::json!({ "code": 101, "stderr": "gauge panicked" }),
        }
    });
}

fn drain_to_newline<R: BufRead>(reader: &mut R) -> std::io::Result<()> {
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            return Ok(());
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            reader.consume(pos + 1);
            return Ok(());
        }
        let len = avail.len();
        reader.consume(len);
    }
}

enum StdioLine {
    Line(Vec<u8>),
    TooLarge,
}

/// Serve project-scoped NDJSON JSON-RPC on stdin/stdout, dispatching all `gauge-tools` RPC
/// methods to `router` AND handling `"method": "cli.exec"` in-process inside the same single
/// worker process so Python `gpy` never spawns a second legacy `_Worker` pool.
pub(crate) fn serve_stdio_with_cli(
    router: &GaugeMcpRouter,
    config: gauge_tools::worker::WorkerConfig,
) -> Result<()> {
    use std::io::Read as _;

    struct EnvCleanupGuard;
    impl Drop for EnvCleanupGuard {
        fn drop(&mut self) {
            gauge_tools::worker::cleanup_all_env_sessions();
        }
    }
    let _cleanup_guard = EnvCleanupGuard;
    register_cli_exec_handler();

    let (tx, rx) = mpsc::channel::<StdioLine>();
    let max_bytes = config.max_request_bytes;
    std::thread::Builder::new()
        .name("gauge-worker-stdio-in".into())
        .spawn(move || {
            let stdin = std::io::stdin();
            let mut reader = std::io::BufReader::new(stdin.lock());
            loop {
                let mut buf = Vec::new();
                let read = (&mut reader)
                    .take(max_bytes as u64 + 1)
                    .read_until(b'\n', &mut buf);
                let Ok(n) = read else { break };
                if n == 0 {
                    break;
                }
                if buf.len() > max_bytes && buf.last() != Some(&b'\n') {
                    if drain_to_newline(&mut reader).is_err() {
                        break;
                    }
                    if tx.send(StdioLine::TooLarge).is_err() {
                        return;
                    }
                    continue;
                }
                if tx.send(StdioLine::Line(buf)).is_err() {
                    return;
                }
            }
            GONE.store(true, Ordering::SeqCst);
            if BUSY.load(Ordering::SeqCst) {
                gauge_engine::process::sidecar::end_as_terminated();
            }
        })?;

    let started_in = std::env::current_dir().ok();
    let mut out = std::io::stdout().lock();
    let write_line = |out: &mut std::io::StdoutLock<'_>, line: &str| -> Result<bool> {
        match writeln!(out, "{line}").and_then(|()| out.flush()) {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(false),
            Err(err) => Err(err.into()),
        }
    };
    for item in rx {
        let buf = match item {
            StdioLine::TooLarge => {
                let err = serde_json::json!({
                    "id": null,
                    "ok": false,
                    "error": {
                        "code": "REQUEST_TOO_LARGE",
                        "message": format!("request exceeded {} bytes", config.max_request_bytes),
                    }
                })
                .to_string();
                if !write_line(&mut out, &err)? {
                    break;
                }
                continue;
            }
            StdioLine::Line(b) => b,
        };
        let line = match std::str::from_utf8(&buf) {
            Ok(s) => s.trim(),
            Err(_) => {
                let err = serde_json::json!({
                    "id": null,
                    "ok": false,
                    "error": { "code": "INVALID_UTF8", "message": "request was not valid UTF-8" }
                })
                .to_string();
                if !write_line(&mut out, &err)? {
                    break;
                }
                continue;
            }
        };
        if line.is_empty() {
            continue;
        }
        BUSY.store(true, Ordering::SeqCst);
        if GONE.load(Ordering::SeqCst) {
            break;
        }
        let (resp, close, _stop) =
            gauge_tools::worker::dispatch_json_line(router, line.as_bytes(), config);
        BUSY.store(false, Ordering::SeqCst);
        if let Some(ref dir) = started_in {
            let _ = std::env::set_current_dir(dir);
        }
        if !write_line(&mut out, &resp.to_string())? || close {
            break;
        }
    }
    Ok(())
}

/// Dispatch either a stateful NDJSON RPC request (`{"id": ..., "method": "...", "params": ...}`)
/// or a legacy CLI argv request (`{"args": [...], "cwd": "...", "stdin": "..."}`) inside one
/// unified worker process sharing `CompiledWorldsheet` caches, GPU device, and `SimEnv`/`VecSimEnv`
/// sessions.
fn answer_unified(
    line: &str,
    routers: &mut HashMap<PathBuf, GaugeMcpRouter>,
) -> (serde_json::Value, bool) {
    let request: serde_json::Value = serde_json::from_str(line).unwrap_or_default();
    if request.get("method").and_then(|v| v.as_str()) == Some("cli.exec") {
        let id = request
            .get("id")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let params = request
            .get("params")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        return (
            serde_json::json!({
                "id": id,
                "ok": true,
                "result": answer_argv(&params),
            }),
            false,
        );
    }
    if request.get("method").and_then(|v| v.as_str()).is_some() {
        let dir = request
            .get("dir")
            .or_else(|| request.get("cwd"))
            .and_then(|v| v.as_str())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("GAUGE_PROJECT_DIR").map(PathBuf::from))
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let key = gauge_paths::canonicalize(&dir).unwrap_or(dir);
        let router = match routers.entry(key.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => match open_router(&key, None) {
                Ok(r) => entry.insert(r.held()),
                Err(error) => {
                    let id = request
                        .get("id")
                        .cloned()
                        .unwrap_or(serde_json::Value::Null);
                    return (
                        serde_json::json!({
                            "id": id,
                            "ok": false,
                            "error": {
                                "code": "PROJECT_OPEN_FAILED",
                                "message": error.to_string(),
                            }
                        }),
                        false,
                    );
                }
            },
        };
        let (resp, close, _stop) = gauge_tools::worker::dispatch_json_line(
            router,
            line.as_bytes(),
            gauge_tools::worker::WorkerConfig::standalone(),
        );
        return (resp, close);
    }
    (answer_argv(&request), false)
}

fn answer_argv(request: &serde_json::Value) -> serde_json::Value {
    let Some(asked) = request["args"].as_array() else {
        return failure(
            2,
            &serde_json::json!({
                "error": { "code": crate::USAGE, "message": "a worker's request has no `args` or `method`" }
            }),
        );
    };
    let asked = asked
        .iter()
        .map(|word| word.as_str().unwrap_or_default().to_owned());
    let cwd = request["cwd"].as_str().map(PathBuf::from);
    let given = request["stdin"].as_str();
    let words = std::iter::once("gauge".to_owned()).chain(asked);
    let args = match Args::try_parse_from(words) {
        Ok(args) => args,
        Err(unread) if unread.use_stderr() => {
            return failure(
                2,
                &serde_json::json!({
                    "error": { "code": crate::USAGE, "message": unread.to_string() }
                }),
            )
        }
        // `--help` and `--version`.
        Err(_) => return serde_json::json!({ "unsupported": true }),
    };
    let requested = requested_project(&args, std::env::var_os("GAUGE_PROJECT_DIR"));
    let supported = match &args.command {
        Some(
            Command::Scene { .. }
            | Command::Audio { .. }
            | Command::Picture { .. }
            | Command::Index { .. }
            | Command::World(_)
            | Command::Catalog(_)
            | Command::Inspect(_),
        ) => true,
        // A direct `edit` (not `--propose`) needs no gauged, and a script it reads from its
        // input is the one the request gives.
        Some(Command::Edit(edit)) => {
            !edit.propose && (edit.script.as_os_str() != "-" || given.is_some())
        }
        // `check` runs in-process when the project has no custom font dirs; a document it
        // reads from its input is the one the request gives.
        Some(Command::Check { project, .. }) => {
            project.as_deref() != Some(std::path::Path::new("-")) || given.is_some()
        }
        Some(Command::Posterior {
            action: crate::posterior::PosteriorAction::Contract,
        }) => true,
        _ => false,
    };
    if !supported {
        return serde_json::json!({ "unsupported": true });
    }
    if let Some(cwd) = &cwd
        && let Err(error) = std::env::set_current_dir(cwd)
    {
        return failure(
            1,
            &error_json(&anyhow::anyhow!("entering {}: {error}", cwd.display())),
        );
    }
    // Where an agent's script asks, only what that agent may, as `gauge` by itself allows; an
    // unsupported request is answered by a `gauge` of its own, which checks it there.
    if let Err(error) = crate::acting::may_run(&args, requested.as_deref()) {
        return failure(1, &error_json(&error));
    }
    // Check after entering `cwd` so relative paths resolve against the caller's directory:
    // projects with custom font directories stay isolated in a fresh process so registered
    // fonts never leak across projects in a long-lived worker.
    let font_project = match &args.command {
        Some(Command::Check { project, .. }) => Some(project.as_deref()),
        Some(Command::Inspect(inspect)) => Some(inspect.project.as_deref()),
        _ => None,
    };
    if let Some(project) = font_project
        && direct::has_project_fonts(project, requested.as_deref())
    {
        return serde_json::json!({ "unsupported": true });
    }
    SAID.with(|said| *said.borrow_mut() = Some(String::new()));
    INPUT.with(|input| *input.borrow_mut() = given.map(str::to_owned));
    let ran = match &args.command {
        Some(Command::Scene { spec }) => direct::run_scene(spec, requested.as_deref()),
        Some(Command::Audio { spec }) => direct::run_audio(spec, requested.as_deref()),
        Some(Command::Picture { spec }) => direct::run_picture(spec, requested.as_deref()),
        Some(Command::Index { media, flash_luma }) => {
            direct::run_index(media, *flash_luma, requested.as_deref())
        }
        Some(Command::World(world)) => direct::run_world(world, requested.as_deref()),
        Some(Command::Catalog(catalog)) => direct::run_catalog(catalog),
        Some(Command::Inspect(inspect)) => direct::run_inspect(inspect, requested.as_deref()),
        Some(Command::Edit(edit)) => {
            direct::run_edit(edit, requested.as_deref(), args.gauged.as_deref())
        }
        Some(Command::Check {
            project,
            fix,
            view,
            view_fps,
        }) => direct::run_check(
            project.as_deref(),
            requested.as_deref(),
            *fix,
            *view,
            *view_fps,
        ),
        Some(Command::Posterior {
            action: crate::posterior::PosteriorAction::Contract,
        }) => crate::posterior::run(&crate::posterior::PosteriorAction::Contract),
        _ => unreachable!("checked supported above"),
    };
    let said = SAID
        .with(|said| said.borrow_mut().take())
        .unwrap_or_default();
    match ran {
        Ok(()) => serde_json::json!({ "code": 0, "stdout": said }),
        Err(error) => {
            let mut answer = failure(1, &error_json(&error));
            answer["stdout"] = said.into();
            answer
        }
    }
}

fn failure(code: i32, error: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({ "code": code, "stderr": error.to_string() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_worker_handles_both_argv_and_stateful_ndjson_rpc_in_one_session() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("project.gauge"),
            "gauge 1\nsequence main rate=24 size=160x90 audio=48000\n  world frame=metric_y_up seconds=1\n    output\n      overlay bg kind=solid start=0 dur=705600000 style=\"{\\\"color\\\":\\\"#101014\\\"}\"\n",
        )
        .expect("write project.gauge");
        let mut routers: HashMap<PathBuf, GaugeMcpRouter> = HashMap::new();

        // 1. Stateful NDJSON RPC `ping` envelope.
        let ping_req = serde_json::json!({
            "id": 1,
            "method": "ping",
            "dir": dir.path().to_string_lossy(),
            "params": {}
        })
        .to_string();
        let (ping_resp, close) = answer_unified(&ping_req, &mut routers);
        assert!(!close);
        assert_eq!(ping_resp["ok"], true);
        assert_eq!(routers.len(), 1);

        // 2. Legacy CLI argv envelope in the same process / session.
        let argv_req = serde_json::json!({
            "args": ["check", "project.gauge"],
            "cwd": dir.path().to_string_lossy(),
        })
        .to_string();
        let (argv_resp, close) = answer_unified(&argv_req, &mut routers);
        assert!(!close);
        assert_eq!(argv_resp["code"], 0, "argv check response: {argv_resp}");
    }

    #[test]
    fn serve_stdio_dispatch_handles_rpc_and_cli_exec_in_single_session() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("project.gauge"),
            "gauge 1\nsequence main rate=24 size=160x90 audio=48000\n  world frame=metric_y_up seconds=1\n    output\n      overlay bg kind=solid start=0 dur=705600000 style=\"{\\\"color\\\":\\\"#101014\\\"}\"\n",
        )
        .expect("write project.gauge");
        let router = open_router(dir.path(), None).expect("open_router").held();
        let cfg = gauge_tools::worker::WorkerConfig::standalone();
        register_cli_exec_handler();

        let (ping_resp, close, _) = gauge_tools::worker::dispatch_json_line(
            &router,
            serde_json::json!({"id": 1, "method": "ping", "params": {}})
                .to_string()
                .as_bytes(),
            cfg,
        );
        assert!(!close);
        assert_eq!(ping_resp["ok"], true);

        let (cli_resp, close, _) = gauge_tools::worker::dispatch_json_line(
            &router,
            serde_json::json!({
                "id": 2,
                "method": "cli.exec",
                "params": {
                    "args": ["check", "project.gauge"],
                    "cwd": dir.path().to_string_lossy(),
                }
            })
            .to_string()
            .as_bytes(),
            cfg,
        );
        assert!(!close);
        assert_eq!(cli_resp["ok"], true);
        assert_eq!(cli_resp["result"]["code"], 0, "cli.exec check: {cli_resp}");

        let (contract_resp, close, _) = gauge_tools::worker::dispatch_json_line(
            &router,
            serde_json::json!({
                "id": 3,
                "method": "cli.exec",
                "params": {
                    "args": ["posterior", "contract"],
                    "cwd": dir.path().to_string_lossy(),
                }
            })
            .to_string()
            .as_bytes(),
            cfg,
        );
        assert!(!close);
        assert_eq!(contract_resp["ok"], true);
        assert_eq!(
            contract_resp["result"]["code"], 0,
            "cli.exec posterior contract: {contract_resp}"
        );
    }
}
