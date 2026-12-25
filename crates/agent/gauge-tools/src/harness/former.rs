//! The names the tools had before the five, which a chat of the built-in agent begun then
//! still calls: each is an alias of the tool that does it now, its arguments said as that
//! tool takes them, so that it passes the same gates. `look` reads with `observe` and solves
//! with `solve`, `edit` is a `tx`, `render` and `make` are `produce`, and `run` is `script`.
//! An MCP client is served none of them.

use super::surface::{CATALOG_FIELDS, FRAME_FIELDS, MEASURE_FIELDS, SOLVERS};
use super::tools::strip_top_level_nulls;
use crate::{GaugeMcpRouter, McpCode, McpError};
use serde_json::{json, Map, Value};

impl GaugeMcpRouter {
    /// The tool once called `name`, asked as it was then.
    pub(crate) fn former(&self, name: &str, arguments: Value) -> Result<Value, McpError> {
        let Value::Object(given) = strip_top_level_nulls(arguments) else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "the arguments are an object",
            ));
        };
        match name {
            "look" => self.former_look(given),
            "edit" => self.former_edit(given),
            "render" => self.produce(with_op(given, render_op)),
            "make" => self.produce(with_op(given, make_op)),
            "run" | "script" => self.run(Value::Object(given)),
            "solve" => self.solve(Value::Object(given)),
            "tx" => self.tx(Value::Object(given)),
            _ => Err(McpError::new(
                McpCode::UnknownTool,
                format!(
                    "unknown tool `{name}`: the tools are {}",
                    super::TOOL_NAMES.join(", ")
                ),
            )),
        }
    }

    /// `look`: a solver's run is `solve`'s, which writes only to the cache, and a projection
    /// into the project `produce` `scene`'s; any other reading is `observe`'s.
    fn former_look(&self, given: Map<String, Value>) -> Result<Value, McpError> {
        if SOLVERS.iter().any(|solver| given.contains_key(*solver)) {
            let projects = given
                .get("proxy")
                .is_some_and(|proxy| proxy.get("project").is_some() || proxy.get("vdtm").is_some());
            if projects {
                return self.produce(with_op(given, |_| "scene"));
            }
            return self.solve(Value::Object(given));
        }
        let has = |fields: &[&str]| given.keys().any(|key| fields.contains(&key.as_str()));
        let measures = given.keys().any(|key| {
            MEASURE_FIELDS.contains(&key.as_str()) && !FRAME_FIELDS.contains(&key.as_str())
        });
        let op = if given.is_empty() {
            "state"
        } else if has(CATALOG_FIELDS) {
            "catalog"
        } else if measures {
            "measure"
        } else if given.len() == 1 && given.contains_key("proposal") {
            // What a proposal would make, as `look` read it: its document.
            return self.observe(json!({
                "op": "state",
                "proposal": given["proposal"],
                "include": ["document"],
            }));
        } else {
            "frame"
        };
        self.observe(with_op(given, |_| op))
    }

    /// `edit`: a transaction on the project as it is now, of the ops its arguments say, through
    /// `tx`'s gates: what it extends, revises or brings forward must be this agent's own.
    fn former_edit(&self, given: Map<String, Value>) -> Result<Value, McpError> {
        if given.contains_key("savePreset") {
            return self.produce(with_op(given, |_| "save_preset"));
        }
        if given.contains_key("carry") {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`carry` is no longer offered: write the recipe's steps under its media with `tx` (`step-add`)",
            ));
        }
        let (revision, _) = self.runtime.get_document(false)?;
        let mut given = given;
        if let Some(id) = given.remove("forward") {
            if !given.is_empty() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`forward` is passed alone: it runs the proposal's own operations again, with no script of this edit's",
                ));
            }
            return self.tx(json!({"baseRevision": revision, "mode": "forward", "proposal": id}));
        }
        let (mode, proposal) = match (given.remove("extend"), given.remove("revise")) {
            (Some(_), Some(_)) => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "pass `extend` or `revise`, not both",
                ))
            }
            (Some(id), None) => ("extend", Some(id)),
            (None, Some(id)) => ("revise", Some(id)),
            (None, None) => ("apply", None),
        };
        let mut ops = Vec::new();
        if let Some(preset) = given.remove("preset") {
            let mut op = json!({"op": "apply-preset", "preset": preset});
            for field in ["sequence", "bindings", "texts"] {
                if let Some(value) = given.remove(field) {
                    op[field] = value;
                }
            }
            ops.push(op);
        }
        if let Some(script) = given.remove("script") {
            ops.push(json!({"op": "script", "script": script}));
        }
        if let Some(Value::Object(restore)) = given.remove("restoreTake") {
            let mut op = Value::Object(restore);
            op["op"] = json!("restore-take");
            ops.push(op);
        }
        if let Some(cast) = given.remove("cast") {
            let lines = match cast {
                Value::String(line) => vec![Value::String(line)],
                Value::Array(lines) => lines,
                other => vec![other],
            };
            ops.push(json!({"op": "set-cast", "lines": lines}));
        }
        let scopes = given.remove("scopes");
        if let Some(other) = given.keys().next() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`edit` is `tx` now, which takes no `{other}` of it"),
            ));
        }
        let mut envelope = json!({"baseRevision": revision, "mode": mode, "ops": ops});
        if let Some(id) = proposal {
            envelope["proposal"] = id;
        }
        if let Some(scopes) = scopes {
            let scopes = match scopes {
                Value::String(at) => vec![Value::String(at)],
                Value::Array(at) => at,
                other => vec![other],
            };
            envelope["verify"] = json!({"scopes": scopes});
        }
        self.tx(envelope)
    }
}

/// `given`, with the `op` that `pick` chooses by it.
fn with_op(
    mut given: Map<String, Value>,
    pick: impl Fn(&Map<String, Value>) -> &'static str,
) -> Value {
    let op = pick(&given);
    given.insert("op".into(), json!(op));
    Value::Object(given)
}

/// `produce`'s op for what `render` was asked.
fn render_op(given: &Map<String, Value>) -> &'static str {
    if given.contains_key("handoff") {
        "handoff"
    } else if given.contains_key("gpb2") {
        "export_gpb2"
    } else if given.contains_key("job") {
        "job"
    } else {
        "render"
    }
}

/// `produce`'s op for what `make` was asked.
fn make_op(given: &Map<String, Value>) -> &'static str {
    if given.contains_key("preview") {
        "preview"
    } else if given.contains_key("job") {
        "job"
    } else {
        "make"
    }
}
