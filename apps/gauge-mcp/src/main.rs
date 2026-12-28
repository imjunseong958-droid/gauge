use std::env;
use std::path::{Path, PathBuf};

// Renders and stills are drawn in this process: `mimalloc` in the workspace's Cargo.toml
// says what that asks of an allocator.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const DEFAULT_HTTP_ADDR: &str = "127.0.0.1:7700";

struct Options {
    directory: PathBuf,
    http: Option<String>,
    print_config: bool,
}

fn main() {
    gauge_runtime::logging::to_stderr();
    gauge_sidecar::forward_termination_signals();
    gauge_tools::init_unified_backends();
    let served = run();
    // A tool that drew in this process, scopes or a still, may have had the GPU brought up on
    // a thread of its own, which the client closing its end does not wait for.
    gauge_tools::settle_gpu("gauge-mcp");
    if let Err(error) = served {
        eprintln!("gauge-mcp: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let directory = env::var_os("GAUGE_PROJECT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let Some(options) = parse_args(&args, directory)? else {
        println!("usage: gauge-mcp [--dir <project-directory>] [--http [<addr>]] [--print-config]");
        return Ok(());
    };
    if options.print_config {
        let executable = env::current_exe().map_err(|error| error.to_string())?;
        let cwd = env::current_dir().map_err(|error| error.to_string())?;
        println!("{}", client_config(&executable, &cwd, &options)?);
        return Ok(());
    }
    let gauged = discover_gauged();
    match options.http.as_deref() {
        Some(bind_addr) => gauge_mcp::serve_http(&options.directory, gauged.as_deref(), bind_addr),
        None => gauge_mcp::serve_stdio(&options.directory, gauged.as_deref()),
    }
}

fn parse_args(args: &[String], mut directory: PathBuf) -> Result<Option<Options>, String> {
    let mut http: Option<String> = None;
    let mut print_config = false;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--dir" | "-d" => {
                index += 1;
                directory = args
                    .get(index)
                    .ok_or_else(|| "gauge-mcp --dir requires a path".to_owned())?
                    .into();
            }
            "--http" => {
                let addr = match args.get(index + 1) {
                    Some(next) if !next.starts_with('-') => {
                        index += 1;
                        next.clone()
                    }
                    _ => DEFAULT_HTTP_ADDR.to_owned(),
                };
                http = Some(addr);
            }
            "--print-config" => print_config = true,
            "--help" | "-h" => return Ok(None),
            option if option.starts_with('-') => {
                return Err(format!("unknown gauge-mcp option: {option}"));
            }
            value => return Err(format!("unexpected argument: {value}")),
        }
        index += 1;
    }
    Ok(Some(Options {
        directory,
        http,
        print_config,
    }))
}

fn client_config(executable: &Path, cwd: &Path, options: &Options) -> Result<String, String> {
    if let Some(bind_addr) = options.http.as_deref() {
        let url = gauge_mcp::http_endpoint_url(bind_addr);
        return serde_json::to_string_pretty(&serde_json::json!({
            "mcpServers": {"gauge": {"url": url}}
        }))
        .map_err(|error| error.to_string());
    }
    let directory = cwd.join(&options.directory);
    let executable = executable
        .to_str()
        .ok_or_else(|| "gauge-mcp executable path is not valid UTF-8".to_owned())?;
    let directory = directory
        .to_str()
        .ok_or_else(|| "gauge-mcp project path is not valid UTF-8".to_owned())?;
    let args = ["--dir", directory];
    serde_json::to_string_pretty(&serde_json::json!({
        "mcpServers": {"gauge": {"command": executable, "args": args}}
    }))
    .map_err(|error| error.to_string())
}

fn discover_gauged() -> Option<PathBuf> {
    Some(gauge_paths::find_gauged_or_default(None))
}
