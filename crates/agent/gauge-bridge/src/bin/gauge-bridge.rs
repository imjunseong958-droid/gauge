//! The bridge as a program of its own: a project's commands in and events out as lines of
//! JSON on stdin and stdout (`gauge_bridge::serve`).

fn main() {
    gauge_runtime::crash::install("bridge");
    gauge_bridge::init_unified_backends();
    gauge_bridge::forward_termination_signals();
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(gauge_bridge::serve_stdio(&args));
}
