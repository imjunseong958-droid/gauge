//! gauge-mcp's integration tests, one test binary, each former test file a module.
//! Tests that override the process-wide generation file ([`gauge_generate::Generator::use_file`])
//! run via [`alone`] so plain `cargo test` isolates them in a subprocess while `cargo nextest`
//! runs each test in its own process directly.

#[cfg(unix)]
mod carry;
#[cfg(unix)]
mod document_steps;
mod harness;
#[cfg(unix)]
mod preset_steps;
mod shot_graph;

/// Run `test` in a process of its own when `cargo test` shares one across tests; under
/// `cargo nextest` each test already has its own process.
#[expect(
    clippy::disallowed_methods,
    reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
)]
pub(crate) fn alone(test: &str) -> bool {
    const MARKER: &str = "GAUGE_MCP_TEST_ALONE";
    if std::env::var_os("NEXTEST").is_some() || std::env::var_os(MARKER).is_some() {
        return true;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--include-ignored"])
        .env(MARKER, "1")
        .output()
        .unwrap();
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && said.contains("test result: ok. 1 passed"),
        "{test}, in a process of its own:\n{said}"
    );
    false
}
