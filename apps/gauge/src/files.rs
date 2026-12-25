//! `gauge preset`: reusable `.gpreset` files saved from and applied to projects.

use crate::{open_router, PresetAction};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::path::Path;

pub(crate) fn run_preset(
    action: &PresetAction,
    directory: &Path,
    gauged: Option<&Path>,
) -> Result<()> {
    let (tool, arguments) = preset_request(action)?;
    let router = open_router(directory, gauged)?;
    let response = router.call(tool, arguments);
    if response["ok"] != true {
        let code = response["error"]["code"].as_str().unwrap_or("PRESET_ERROR");
        let message = response["error"]["message"]
            .as_str()
            .unwrap_or("preset operation failed");
        return Err(crate::coded(code, format!("{code}: {message}")));
    }
    let mut result = response["result"].clone();
    // Images remain available in the editor and MCP response; the terminal
    // prints their paths, without megabytes of inline image data.
    fn omit_images(value: &mut Value) {
        match value {
            Value::Object(fields) => {
                fields.remove("imageBase64");
                fields.remove("audioBase64");
                for value in fields.values_mut() {
                    omit_images(value);
                }
            }
            Value::Array(values) => {
                for value in values {
                    omit_images(value);
                }
            }
            _ => {}
        }
    }
    omit_images(&mut result);
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn preset_request(action: &PresetAction) -> Result<(&'static str, Value)> {
    Ok(match action {
        PresetAction::List => ("look", json!({"presets": true})),
        PresetAction::Show { file } => ("look", json!({"preset": file})),
        PresetAction::Save {
            file,
            name,
            sequence,
        } => (
            "edit",
            json!({"savePreset": file, "name": name, "sequence": sequence}),
        ),
        PresetAction::Apply {
            file,
            bindings,
            texts,
            params,
            beats,
            sequence,
        } => {
            let mut media = serde_json::Map::new();
            for binding in bindings {
                let (slot, source) = binding
                    .split_once('=')
                    .context("--bind needs SLOT=MEDIA or SLOT=MEDIA@FROM")?;
                let (id, from) = source.split_once('@').unwrap_or((source, "0f"));
                if slot.is_empty() || id.is_empty() || from.is_empty() {
                    bail!("empty slot, media or source start in --bind");
                }
                if media
                    .insert(slot.into(), json!({"media": id, "from": from}))
                    .is_some()
                {
                    bail!("duplicate binding for `{slot}`");
                }
            }
            for slot in beats {
                let binding = media
                    .get_mut(slot)
                    .with_context(|| format!("--beats {slot}: bind `{slot}` with --bind"))?;
                binding["beats"] = json!(true);
            }
            let mut overrides = serde_json::Map::new();
            for text in texts {
                let (clip, value) = text
                    .split_once('=')
                    .context("--text needs TEMPLATE_CLIP=TEXT")?;
                if clip.is_empty() {
                    bail!("empty text slot");
                }
                if overrides.insert(clip.into(), json!(value)).is_some() {
                    bail!("duplicate text for `{clip}`");
                }
            }
            let mut param_overrides = serde_json::Map::new();
            for param in params {
                let (name, value) = param.split_once('=').context("--param needs NAME=VALUE")?;
                if name.is_empty() {
                    bail!("empty param name");
                }
                if param_overrides.insert(name.into(), json!(value)).is_some() {
                    bail!("duplicate param `{name}`");
                }
            }
            (
                "edit",
                json!({
                    "preset": file,
                    "bindings": media,
                    "texts": overrides,
                    "params": param_overrides,
                    "sequence": sequence,
                }),
            )
        }
    })
}
