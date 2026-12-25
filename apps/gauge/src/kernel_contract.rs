//! What `gauge contract kernel` prints: the programmable kernel surface as the engine's catalog
//! says it (`kernel.fx` and `kernel.transition` in [`Catalog::builtin`], and every
//! standard-library kernel of [`kernel_stdlib::ALL`]), as JSON or as the Python module the SDK
//! builds `gpy.kernel` from (`sdk/python/gpy/_kernel_catalog.py`).
//!
//! The catalog is the one place the surface is said; the JSON and the Python are two
//! projections of it, so the SDK cannot name an operator, a parameter or a kernel the engine
//! does not have, nor lack one it has. A test below fails while the checked-in Python module is
//! not what this prints.

use gauge_model::kernel_stdlib::{self, KernelStdlibKind};
use gauge_model::{Catalog, FxDef, ParamDef, ParamType, Value};
use serde_json::{json, Value as Json};

/// The command that writes the SDK's module, as its header and a failing test say it.
pub(crate) const PYTHON_COMMAND: &str =
    "cargo run -p gauge-cli -- contract kernel --python --out sdk/python/gpy/_kernel_catalog.py";

/// The SDK's module, from the repository's root.
#[cfg(test)]
const PYTHON_MODULE: &str = "sdk/python/gpy/_kernel_catalog.py";

fn kernel_fx() -> &'static FxDef {
    Catalog::builtin()
        .fx("kernel.fx")
        .expect("the catalog has kernel.fx")
}

fn kernel_transition() -> &'static FxDef {
    Catalog::builtin()
        .fx("kernel.transition")
        .expect("the catalog has kernel.transition")
}

fn audio_kernel() -> &'static FxDef {
    Catalog::builtin()
        .fx("audio.kernel")
        .expect("the catalog has audio.kernel")
}

/// The operators `kernel.fx` takes, in the catalog's order.
fn ops() -> (&'static [String], &'static str) {
    let op = kernel_fx().find("op").expect("kernel.fx has op");
    match &op.ty {
        ParamType::Enum(options) => (options, op.doc.as_str()),
        other => panic!(
            "kernel.fx op is a {} where a choice was meant",
            other.name()
        ),
    }
}

/// The `op` of `kernel.fx@1` that runs a standard-library kernel of `kind`, as the document's
/// check asks it (`kernel.stdlib_kind`): `map` on a picture, `surface` on a `gen=mesh` clip's
/// surface, and none for a transition, which `kernel.transition@1` runs.
const fn op_of(kind: KernelStdlibKind) -> Option<&'static str> {
    match kind {
        KernelStdlibKind::Optics | KernelStdlibKind::Effect => Some("map"),
        KernelStdlibKind::Surface => Some("surface"),
        KernelStdlibKind::Transition => None,
    }
}

fn default_json(value: &Value) -> Json {
    match value {
        Value::Number(number) => json!(number),
        Value::Bool(yes) => json!(yes),
        Value::Text(text) | Value::Enum(text) => json!(text),
        Value::Color(color) => json!(color.to_string()),
    }
}

fn param_json(param: &ParamDef) -> Json {
    let mut out = json!({
        "name": param.name,
        "type": param.ty.name(),
        "default": default_json(&param.default),
        "doc": param.doc,
    });
    if let Some(min) = param.min {
        out["min"] = json!(min);
    }
    if let Some(max) = param.max {
        out["max"] = json!(max);
    }
    out
}

fn fx_json(def: &FxDef) -> Json {
    json!({
        "id": format!("{}@{}", def.id, def.version),
        "doc": def.doc,
        "params": def.params.iter().map(param_json).collect::<Vec<_>>(),
    })
}

/// What `gauge contract kernel` prints: `kernel.fx`, `kernel.transition`, and `audio.kernel`
/// with their parameters, the five kernel execution domains, the operators of `kernel.fx`,
/// and each standard-library kernel with its kind, the effect and `op` that run it, what it
/// does and its parameters' defaults.
pub(crate) fn contract() -> Json {
    let (ops, ops_doc) = ops();
    json!({
        "fx": fx_json(kernel_fx()),
        "transition": fx_json(kernel_transition()),
        "audio": fx_json(audio_kernel()),
        "domains": kernel_stdlib::DOMAINS,
        "ops": ops,
        "opsDoc": ops_doc,
        "stdlib": kernel_stdlib::ALL.iter().map(|entry| json!({
            "id": entry.id,
            "kind": entry.kind.name(),
            "fx": entry.kind.host_fx(),
            "op": op_of(entry.kind),
            "summary": entry.summary,
            "defaults": entry.defaults,
        })).collect::<Vec<_>>(),
    })
}

/// A Python string literal of `text`. A JSON string is one: Python reads each of its escapes.
fn py_str(text: &str) -> String {
    serde_json::to_string(text).expect("a string is JSON")
}

/// A Python float literal of `number`, which is finite: Rust writes the shortest digits that
/// read back as it, and a `.0` on a whole number, as Python's `repr` does.
fn py_float(number: f64) -> String {
    assert!(number.is_finite(), "a catalog's numbers are finite");
    format!("{number:?}")
}

/// A Python float literal of a kernel's default, which the catalog holds as an `f32`: the
/// shortest digits that read back as that `f32`, as the catalog's source writes it.
fn py_f32(number: f32) -> String {
    assert!(number.is_finite(), "a catalog's numbers are finite");
    format!("{number:?}")
}

fn py_value(value: &Value) -> String {
    match value {
        Value::Number(number) => py_float(*number),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Text(text) | Value::Enum(text) => py_str(text),
        Value::Color(color) => py_str(&color.to_string()),
    }
}

fn py_params(def: &FxDef) -> String {
    def.params
        .iter()
        .map(|param| {
            format!(
                "    ({}, {}, {}, {}),\n",
                py_str(&param.name),
                py_str(param.ty.name()),
                py_value(&param.default),
                py_str(&param.doc)
            )
        })
        .collect()
}

/// The SDK's `_kernel_catalog.py`, without its last newline (`say!` writes that).
pub(crate) fn python() -> String {
    let fx = kernel_fx();
    let transition = kernel_transition();
    let audio = audio_kernel();
    let (ops, ops_doc) = ops();
    let mut out = String::new();
    out.push_str(&format!(
        "\"\"\"The engine's programmable kernel surface, as its catalog says it: the operators of
`kernel.fx`, the parameters of `kernel.fx`, `kernel.transition`, and `audio.kernel`, the
compiler execution domains, and every standard-library kernel.

Generated from the engine's catalog (`gauge_model::Catalog::builtin()` and
`gauge_model::kernel_stdlib::ALL`) by

    {PYTHON_COMMAND}

Do not edit it: `gauge.kernel` builds its public names from it, and a test of the `gauge` crate
fails while it is not what that command writes.
\"\"\"

FX = {fx_id}
\"\"\"The effect a `Kernel` is.\"\"\"

TRANSITION = {transition_id}
\"\"\"The transition a `Transition` is.\"\"\"

AUDIO_FX = {audio_id}
\"\"\"The effect an `AudioKernel` is.\"\"\"

DOMAINS = (
{domains})
\"\"\"All five execution domains of Gauge's unified E-Graph/AD/WGSL kernel compiler.\"\"\"

OPS = (
{ops})
\"\"\"Each `op` of `kernel.fx`, in the engine's order.\"\"\"

OPS_DOC = {ops_doc}
\"\"\"What the engine says of the operators.\"\"\"

FX_PARAMS = (
{fx_params})
\"\"\"Each parameter of `kernel.fx`: `(name, type, default, doc)`.\"\"\"

TRANSITION_PARAMS = (
{transition_params})
\"\"\"Each parameter of `kernel.transition`: `(name, type, default, doc)`.\"\"\"

AUDIO_PARAMS = (
{audio_params})
\"\"\"Each parameter of `audio.kernel`: `(name, type, default, doc)`.\"\"\"

STDLIB = (
{stdlib})
\"\"\"Each standard-library kernel, in the engine's order: `(id, kind, fx, op, summary,
defaults)`. `kind` is `optics`, `effect`, `transition` or `surface`; `fx` the effect or
transition that runs it; `op` the `op` of `kernel.fx` it runs under (`map` on a picture,
`surface` on a `gen=mesh` clip), or None for a transition; `defaults` its `p0`..`p7` where a
document gives none.\"\"\"",
        fx_id = py_str(&format!("{}@{}", fx.id, fx.version)),
        transition_id = py_str(&format!("{}@{}", transition.id, transition.version)),
        audio_id = py_str(&format!("{}@{}", audio.id, audio.version)),
        domains = kernel_stdlib::DOMAINS
            .iter()
            .map(|domain| format!("    {},\n", py_str(domain)))
            .collect::<String>(),
        ops = ops
            .iter()
            .map(|op| format!("    {},\n", py_str(op)))
            .collect::<String>(),
        ops_doc = py_str(ops_doc),
        fx_params = py_params(fx),
        transition_params = py_params(transition),
        audio_params = py_params(audio),
        stdlib = kernel_stdlib::ALL
            .iter()
            .map(|entry| {
                format!(
                    "    (\n        {},\n        {},\n        {},\n        {},\n        {},\n        ({}),\n    ),\n",
                    py_str(entry.id),
                    py_str(entry.kind.name()),
                    py_str(entry.kind.host_fx()),
                    op_of(entry.kind).map_or_else(|| "None".to_owned(), py_str),
                    py_str(entry.summary),
                    entry
                        .defaults
                        .iter()
                        .map(|number| py_f32(*number))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .collect::<String>(),
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The SDK's kernel module is what the catalog prints: an operator, a parameter or a
    /// kernel added to the engine reaches Python when the module is made again.
    #[test]
    fn the_python_kernel_module_is_what_the_catalog_prints() {
        let checkout = crate::checkout().expect("this crate is two folders into its checkout");
        let path = checkout.join(PYTHON_MODULE);
        let written = std::fs::read_to_string(&path)
            .unwrap_or_else(|why| panic!("{} cannot be read: {why}", path.display()));
        let printed = format!("{}\n", python());
        assert!(
            written == printed,
            "{PYTHON_MODULE} is not what the engine's catalog says; make it again with\n\n    {PYTHON_COMMAND}\n"
        );
    }

    /// Every standard-library kernel is listed with the effect and the `op` the document's
    /// check runs it under, and every `op` a kernel names is one `kernel.fx` takes.
    #[test]
    fn each_kernel_names_an_op_kernel_fx_takes() {
        let (ops, _) = ops();
        let said = contract();
        let stdlib = said["stdlib"].as_array().expect("a list");
        assert_eq!(stdlib.len(), kernel_stdlib::ALL.len());
        for entry in stdlib {
            match entry["op"].as_str() {
                Some(op) => assert!(ops.iter().any(|known| known == op), "{entry}"),
                None => assert_eq!(entry["fx"], "kernel.transition@1", "{entry}"),
            }
        }
        assert!(ops.iter().any(|op| op == "surface"));
    }
}
