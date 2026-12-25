//! The bridge as a program of its own: a project's commands in and events out as lines of
//! JSON on stdin and stdout (`kerf_bridge::serve`).

fn main() {
    kerf_runtime::crash::install("bridge");
    kerf_bridge::init_unified_backends();
    kerf_bridge::forward_termination_signals();
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(kerf_bridge::serve_stdio(&args));
}
