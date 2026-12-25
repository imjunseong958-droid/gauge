//! Gauge's MCP server as the programs run as a chat's agent are told of it: its name,
//! the program that serves it, and its tools by name. The tools themselves are
//! `gauge_protocol::TOOL_NAMES`; nothing here or in a backend lists them again.

use gauge_paths::program_path;
use gauge_protocol::TOOL_NAMES;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The name the server goes by in a program's configuration.
pub(crate) const NAME: &str = "gauge";

/// Transport for a user-configured external MCP server (`~/.gauge/mcp.json` or
/// `<project>/.gauge/mcp.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExternalMcpTransport {
    /// Local MCP server spawned over stdio.
    Stdio {
        command: String,
        args: Vec<String>,
        env: BTreeMap<String, String>,
    },
    /// Remote MCP server reached over Streamable HTTP (`http://` or `https://`).
    Http {
        url: String,
        headers: BTreeMap<String, String>,
    },
}

/// One user-configured external MCP server passed into chat backends alongside Gauge's own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalMcpServer {
    pub transport: ExternalMcpTransport,
    /// Optional allowlist of tool names exposed by this server; `None` allows all tools.
    pub tools: Option<Vec<String>>,
}

/// Whether `name` can name an external MCP server: non-empty, safe as a CLI/TOML/tool-prefix
/// identifier, and never `"gauge"` (reserved for Gauge's own MCP server).
pub fn valid_external_server_name(name: &str) -> bool {
    !name.is_empty()
        && !name.eq_ignore_ascii_case(NAME)
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
}

/// What Claude Code puts before the name of each of the server's tools.
pub const CLAUDE_PREFIX: &str = "mcp__gauge__";

/// Every way Claude Code's versions name the server's tools for `--allowedTools`: the
/// server, a wildcard, and each tool by its qualified name, so that none is held back by
/// a version that reads only one of the three.
pub(crate) fn claude_allowlist() -> String {
    let mut names = vec!["mcp__gauge".to_owned(), format!("{CLAUDE_PREFIX}*")];
    names.extend(
        TOOL_NAMES
            .iter()
            .map(|tool| format!("{CLAUDE_PREFIX}{tool}")),
    );
    names.join(",")
}

/// The tools as a guide written for an agent lists them: `look, edit, render, make, run`.
pub(crate) fn tools_said() -> String {
    TOOL_NAMES.join(", ")
}

/// The program that serves Gauge's tools over MCP, and what it is given before `--dir`.
pub(crate) struct McpProgram {
    pub(crate) program: PathBuf,
    pub(crate) args: &'static [&'static str],
}

impl McpProgram {
    /// The program `path` names, given nothing before `--dir`.
    #[cfg(test)]
    pub(crate) fn named(path: &str) -> Self {
        Self {
            program: path.into(),
            args: &[],
        }
    }
}

/// The studio's argument that has it serve Gauge's tools as `gauge-mcp` does, without a window:
/// `grain --serve-mcp --dir <project>`, which `grain_bridge::serve_mcp` / `gauge-bridge` answers.
pub const SERVE_MCP: &str = "--serve-mcp";

/// `GAUGE_MCP_BIN`, then `gauge-mcp` beside gauged, then beside this program, then GRAIN
/// itself, which proxies the same tools: a `gauge-mcp` that was never built, or that is not
/// where gauged is, does not keep a program from them.
pub(crate) fn find_gauge_mcp(gauged: &Path) -> Option<McpProgram> {
    let program = std::env::current_exe().ok();
    mcp_program(
        std::env::var_os("GAUGE_MCP_BIN").map(PathBuf::from),
        program_path(gauged, std::env::var_os("PATH").as_deref()).as_deref(),
        program.as_deref(),
    )
}

fn mcp_program(
    named: Option<PathBuf>,
    gauged: Option<&Path>,
    program: Option<&Path>,
) -> Option<McpProgram> {
    if let Some(named) = named.filter(|path| !path.as_os_str().is_empty()) {
        return Some(McpProgram {
            program: named,
            args: &[],
        });
    }
    let name = gauge_paths::binary_name("gauge-mcp");
    let beside = [gauged, program]
        .into_iter()
        .flatten()
        .filter_map(|path| Some(path.parent()?.join(&name)))
        .find(|path| path.is_file());
    if let Some(beside) = beside {
        return Some(McpProgram {
            program: beside,
            args: &[],
        });
    }
    // Only the GRAIN desktop binary reads `--serve-mcp`: a test's program, or another that loads
    // this library, is not one to run as a server.
    let editor = program.filter(|path| path.file_stem().is_some_and(|stem| stem == "grain"))?;
    Some(McpProgram {
        program: editor.to_owned(),
        args: &[SERVE_MCP],
    })
}
