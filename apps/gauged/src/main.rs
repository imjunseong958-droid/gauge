//! Standalone Gauge runtime daemon.

use gauge_runtime::{run_ipc, run_stdio, EndpointAddress, RuntimeClient};
use std::env;
use std::io;
use std::path::PathBuf;

fn main() {
    gauge_runtime::crash::install("gauged");
    let args: Vec<String> = env::args().collect();
    if args.get(1).map(String::as_str) == Some("merge-driver") {
        // Git merges project.gauge through this: `gauged merge-driver %O %A %B %P`,
        // and shows what it writes on stderr.
        gauge_runtime::logging::to_stderr();
        std::process::exit(gauge_collab::run_merge_driver(&args[2..]));
    }
    gauge_sidecar::forward_termination_signals();
    let directory = args
        .windows(2)
        .find(|pair| pair[0] == "--dir")
        .map(|pair| PathBuf::from(&pair[1]))
        .or_else(|| env::var_os("GAUGE_PROJECT_DIR").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from(".gauge/runtime"));
    gauge_runtime::logging::to_project(&directory);
    gauge_runtime::init_unified_backends();
    let result = if args.iter().any(|arg| arg == "--endpoint") {
        // Print where clients reach this project's daemon: `<dir>/.gauged.sock`,
        // or a per-user socket when that path is too long for the OS.
        RuntimeClient::new(&directory).map(|client| match client.endpoint() {
            EndpointAddress::Unix { path } => println!("{}", path.display()),
            EndpointAddress::WindowsNamedPipe { name } => println!("{name}"),
        })
    } else if args.iter().any(|arg| arg == "--stdio") {
        run_stdio(
            &directory,
            io::stdin().lock(),
            io::BufWriter::new(io::stdout().lock()),
        )
    } else {
        run_ipc(&directory)
    };
    if let Err(error) = result {
        eprintln!(
            "{}",
            serde_json::to_string(&error).unwrap_or_else(|_| error.message.clone())
        );
        std::process::exit(1);
    }
}
