//! The language reference given to agents.
//!
//! The grammar is fixed text kept beside the parser; every property, effect,
//! transition, and generator comes from the catalog, so the reference never
//! drifts from what the kernel accepts.

use crate::text::{number, print_value};
use gauge_model::{Catalog, Domain, FxDef, FxKind, ParamDef, ParamType};
use std::fmt::Write as _;

const GRAMMAR: &str = r#"# Gauge edit script

A project is a `.gauge` document. A script changes it: one operation a
line, in order, all or none.

## Times
- Positions: sequence timecode (`01:00:04:12`, drop-frame `01:00:04;12`), offset
  (`96f`, `4.5s`, `705600000fl`), or anchor (`end`, `<id>.start`, `<id>.end`) + optional delta.
- Durations: `00:00:02:12`, `60f`, `2.5s`, or `fl` flicks.
- Keyframes: `opacity={0f:0 12f:1:ease}` (`linear`, `hold`, `ease-in`, `ease-out`, `ease`, or `0.2,0.8,0.4,1`). Expr `(t*90)`: math + `audio/bass/mid/high/onset(<source>[,dt])`.
- Macros: `let`, `for i in 0..4 ... end` (`${i*24f}`).

## Operations
```
use <sequence>  choose a sequence
media add <id> path="…" rate=<fps> dur=<dur> [tc=<tc>] [video=WxH [alpha=true]] [audio=<n>ch@<hz>] [reel="…"]
media replace <id> <same as media add>  swap an id's file
media relink <id> path="…"  ·  media remove <id>
media sync m2 with=m1@1.5s  m2 recorded what m1 did, 1.5s into it
sequence add <id> rate=<fps> size=WxH [name="…"] [start=<tc>] [color=rec2100-pq|rec2100-hlg] [metres=<m>]  ·  sequence set|remove <id> …
warp knots={<obs>-><world>[@interp] …}|bullet_time|rewind|compose|remove
world set|remove  a sequence's Layer-P 4D physical world and Layer-E output graph
output cut <id> observer=<cam> out=<flicks> dur=<flicks> world=<flicks> [scale=<rate>] [audio_observer=<mic>] [audio_offset=<flicks>] [transition=<id> transition_dur=<flicks>] [opacity=<0..1>]
output optical_op|audio_op <id> kind=<kind> [op=<op>] [code="…"] [params="…"] [start=<flicks> dur=<flicks>] [opacity=<0..1>] [mix=<0..1>] [enabled=true|false]
output overlay <id> kind=<kind> start=<flicks> dur=<flicks> [text="…"] [rect=x,y,w,h] [opacity=<0..1>] [stage=pre_grade|post_grade|burn_in] [enabled=true|false]
output toggle optical_op|audio_op|overlay <id> enabled=true|false  ·  output remove cut|optical_op|audio_op|overlay <id>
step <media> add [<n>] <step>  ·  step <media> set <n> <step|k=v>  ·  step <media> remove <n>
```

Media Gauge or a model makes has `step` lines after `media add`: `render <sequence> {name}
[size=WxH] [rate=<fps>] [pass=ids|depth|relative|normals|motion|clay|cue] [matte=<id>] [only=filmed]`
(guide, no sound; `{x.gpb2}`: Posterior v2 `[policy=<mode>] [preserve=<precision>]`),
`generate model=<name> prompt="…" [guide=|guide_<name>=|first=|last=|ref=<file>[@first|@last|@<n>f|@<s>s]]
[signal=<id>] [moves=<id>] [cast=<name>] [style=<name>] [seconds=<n>] [size=WxH] [seed=<n>] [out={name}]`,
or `join {part} … {name}`.
"#;

const COMPACT_GRAMMAR: &str = r#"# Gauge edit script

One operation per line, in order, all or none. Full grammar & docs: `gauge://reference` or `observe(op="catalog", help="reference")`.

- Positions: timecode (`01:00:04:12`), offset (`96f`, `4.5s`, `705600000fl`), or anchor (`end`, `<id>.start`, `<id>.end`) + optional `±delta`.
- Keyframes: `{0f:0 12f:1:ease}` (`linear|hold|ease-in|ease-out|ease|x1,y1,x2,y2`); expr `(t*90)`; macros `let`, `for ... end`.
- Commands: `use`, `media add|replace|relink|remove|sync`, `sequence add|set|remove`, `warp`, `world set|remove`, `output cut|optical_op|audio_op|overlay|toggle|remove`, `step`.
"#;

/// Compact Turn-0 language reference for agents: keeps the edit script summary,
/// Layer-P/E properties, 3D/4D generators, audio DSP, and unified `kernel.fx@1` /
/// `kernel.transition@1` surface inline while directing full parameter docs to
/// `observe(op="catalog", effect="...")` or `gauge://reference`.
pub fn reference_compact(catalog: &Catalog) -> String {
    let mut out = String::from(COMPACT_GRAMMAR);

    for domain in [Domain::Video, Domain::Audio] {
        let mut names = Vec::new();
        for param in catalog.props(domain) {
            if domain == Domain::Video && BRIEF_PHYSICS_PROPS.contains(&param.name.as_str()) {
                continue;
            }
            names.push(format!("`{}={}`", param.name, print_value(&param.default)));
        }
        let extra = if domain == Domain::Video {
            "\n- Physics/PBR/cel/ink/border props (`vel_x..z`, `mass`, `restitution`, `friction`, `world_gravity`, `linear_drag`, `pin_distance`, `stretch`, `bending`, `cloth_pin`, `wind_x`, `wind_z`, `roughness`, `metallic`, `emissive`, `cel_bands`, `ink`, `ink_color`, `border_mode`): `observe(op=\"catalog\", effect=\"<prop>\")`."
        } else {
            ""
        };
        writeln!(
            out,
            "\n## {} properties\n{}{extra}",
            capitalized(domain.name()),
            names.join(", ")
        )
        .expect("writing to a String cannot fail");
    }

    writeln!(
        out,
        "\n## Unified programmable kernels (DSL guide: `observe(op=\"catalog\", help=\"kernel\")`)\n\
         - `kernel.fx@1` (video): `op=map|blur|unsharp|bloom|bokeh|sdf_outline|surface|lut`, `stdlib`, `code`, `aux`, `file`, `p0..p7`, `c0`, `c1`, `mix`. `map` reads optional auxiliary source `aux` (`sample(aux, uv)`) and 3D AOVs (`depth`, `normal`, `velocity`, `ids`); `surface` shades `visual_mesh`; `lut` applies `.cube`/`.3dl` `file` (`p0=1` linear).\n\
         - `kernel.transition@1` (video): `stdlib=transition.dissolve`, `code`, `aux`, `p0..p7`, `c0`, `c1` mixing `a`, `b`, and progress `u`; optional `aux` is a third picture (`sample(aux, uv)`)."
    )
    .expect("writing to a String cannot fail");

    let audio_fx: Vec<String> = catalog
        .all()
        .filter(|fx| fx.domain == Domain::Audio && fx.kind == FxKind::Effect)
        .map(|fx| format!("`{}@{}`", fx.id, fx.version))
        .collect();
    let audio_tr: Vec<String> = catalog
        .all()
        .filter(|fx| fx.domain == Domain::Audio && fx.kind == FxKind::Transition)
        .map(|fx| format!("`{}@{}`", fx.id, fx.version))
        .collect();
    writeln!(
        out,
        "\n## Audio DSP\n- Effects: {}\n- Transitions: {}",
        audio_fx.join(", "),
        audio_tr.join(", ")
    )
    .expect("writing to a String cannot fail");

    writeln!(out, "\n## 3D/4D generators").expect("writing to a String cannot fail");
    for fx in catalog
        .all()
        .filter(|fx| fx.kind == FxKind::Generator && fx.id != gauge_model::SHAPE_OUTLINE)
    {
        let kept = BRIEF
            .iter()
            .find(|(id, _)| *id == fx.id.as_str())
            .map(|(_, list)| *list);
        let params: Vec<String> = fx
            .params
            .iter()
            .filter(|p| kept.is_none_or(|list| list.contains(&p.name.as_str())))
            .map(|p| format!("{}={}", p.name, print_value(&p.default)))
            .collect();
        let more = fx.params.len().saturating_sub(params.len());
        if more > 0 {
            writeln!(
                out,
                "- `{}@{}`: {} (+{more})",
                fx.id,
                fx.version,
                params.join(", ")
            )
            .expect("writing to a String cannot fail");
        } else if params.is_empty() {
            writeln!(out, "- `{}@{}`", fx.id, fx.version).expect("writing to a String cannot fail");
        } else {
            writeln!(out, "- `{}@{}`: {}", fx.id, fx.version, params.join(", "))
                .expect("writing to a String cannot fail");
        }
    }
    out
}

pub fn reference(catalog: &Catalog) -> String {
    let mut out = String::from(GRAMMAR);
    for domain in [Domain::Video, Domain::Audio] {
        writeln!(out, "\n## {} properties", capitalized(domain.name()))
            .expect("writing to a String cannot fail");
        for param in catalog.props(domain) {
            writeln!(out, "- {}", describe(param)).expect("writing to a String cannot fail");
        }
    }

    writeln!(out, "\n{UNIFIED_KERNELS}").expect("writing to a String cannot fail");
    for id in ["kernel.fx", "kernel.transition", gauge_model::SHAPE_OUTLINE] {
        if let Some(fx) = catalog.fx(id) {
            out.push_str(&fx_reference(fx));
        }
    }

    writeln!(out, "\n## Audio effects & transitions").expect("writing to a String cannot fail");
    for fx in catalog
        .all()
        .filter(|fx| fx.domain == Domain::Audio && fx.kind != FxKind::Generator)
    {
        out.push_str(&fx_listed(fx));
    }

    writeln!(
        out,
        "\n## Kernel stdlib (`stdlib=...`, inspect parameters with `observe(op=\"catalog\", effect=id)`)"
    )
    .expect("writing to a String cannot fail");
    for (heading, kind) in [
        (
            "Optics (`kernel.fx@1`)",
            gauge_model::kernel_stdlib::KernelStdlibKind::Optics,
        ),
        (
            "Effects (`kernel.fx@1`)",
            gauge_model::kernel_stdlib::KernelStdlibKind::Effect,
        ),
        (
            "Surface (`kernel.fx@1 op=surface` on `gen=mesh@1`)",
            gauge_model::kernel_stdlib::KernelStdlibKind::Surface,
        ),
        (
            "Transitions (`kernel.transition@1`)",
            gauge_model::kernel_stdlib::KernelStdlibKind::Transition,
        ),
    ] {
        let ids: Vec<String> = gauge_model::kernel_stdlib::ALL
            .iter()
            .filter(|e| e.kind == kind)
            .map(|e| format!("`{}`", e.id))
            .collect();
        writeln!(out, "- {heading}: {}", ids.join(", ")).expect("writing to a String cannot fail");
    }

    writeln!(out, "\n## 3D/4D generators").expect("writing to a String cannot fail");
    for fx in catalog.all().filter(|fx| fx.kind == FxKind::Generator) {
        out.push_str(&fx_listed(fx));
    }
    out
}

const UNIFIED_KERNELS: &str = "## Unified programmable kernels
All visual effects and video transitions run through `kernel.fx@1` and `kernel.transition@1`:
- `kernel.fx@1` provides the 8-operator basis via `op`: `map` (E-Graph-fused 2D Kernel DSL reading color, optional `aux` track, plus 3D `depth`, `normal`, `velocity`, `ids` AOVs), `blur`, `unsharp`, `bloom`, `bokeh`, `sdf_outline`, `surface` (3D manifold DSL on `gen=mesh@1`), and `lut` (`.cube`/`.3dl` 3D LUT via `file`; `p0=1` linear).
- `kernel.transition@1` mixes outgoing `a` and incoming `b` by progress `u` (0..1) using `stdlib` (default `transition.dissolve`) or inline `code`; an optional `aux=<track>` is a third picture, a map of where `b` comes in first (`transition.track_wipe`).";

/// Secondary 3D physics, PBR material, and outline-border properties summarized on one line in
/// [`reference_compact`] (full descriptions remain in [`reference`] and `look`).
const BRIEF_PHYSICS_PROPS: &[&str] = &[
    "mass",
    "restitution",
    "friction",
    "world_gravity",
    "vel_x",
    "vel_y",
    "vel_z",
    "linear_drag",
    "pin_distance",
    "stretch",
    "bending",
    "cloth_pin",
    "wind_x",
    "wind_z",
    "roughness",
    "metallic",
    "emissive",
    "cel_bands",
    "ink",
    "ink_color",
    "border_mode",
];

/// The generators with the most parameters, each with the ones the reference keeps: those a
/// first line of one is written with. `look` with `effect` lists them all, as it does for
/// every effect, so the reference has room for what every edit is written by.
const BRIEF: &[(&str, &[&str])] = &[
    ("audio.atomic", &[]),
    ("audio.compressor", &[]),
    ("audio.delay", &[]),
    ("audio.denoise", &[]),
    ("audio.foley", &[]),
    ("audio.gate", &[]),
    ("audio.kernel", &[]),
    ("camera", &["pan", "tilt", "roll", "fov"]),
    (
        "mesh",
        &["kind", "width", "height", "length", "color", "file"],
    ),
    (
        "particles",
        &[
            "rate",
            "life",
            "velocity",
            "direction",
            "gravity",
            "size",
            "color",
        ],
    ),
    (
        "shape",
        &[
            "kind",
            "width",
            "height",
            "fill",
            "stroke",
            "stroke_width",
            "trim_end",
        ],
    ),
    ("sound", &["track", "kind"]),
    (
        "title",
        &[
            "text",
            "size",
            "color",
            "font",
            "align",
            "reveal",
            "reveal_by",
        ],
    ),
];

/// One effect, transition, or generator as the reference lists it: all of it, or for one in
/// [`BRIEF`] the parameters kept there and where the others are.
fn fx_listed(fx: &FxDef) -> String {
    let Some((_, kept)) = BRIEF.iter().find(|(id, _)| *id == fx.id.as_str()) else {
        return fx_reference(fx);
    };
    let mut out = fx_heading(fx);
    let mut left = 0;
    for param in &fx.params {
        if kept.contains(&param.name.as_str()) {
            writeln!(out, "  - {}", describe(param)).expect("writing to a String cannot fail");
        } else {
            left += 1;
        }
    }
    if left > 0 {
        let label = if kept.is_empty() { "params" } else { "more" };
        writeln!(
            out,
            "  - {left} {label}: `look` with `effect: \"{}\"`",
            fx.id
        )
        .expect("writing to a String cannot fail");
    }
    out
}

/// One catalog definition as the reference lists it: its id, domain, and
/// doc, then a line per parameter.
pub fn property_reference(param: &ParamDef) -> String {
    format!("- {}\n", describe(param))
}

/// The line an effect, transition, or generator starts with: its id, domain, and doc.
fn fx_heading(fx: &FxDef) -> String {
    format!(
        "- `{}@{}` ({}): {}\n",
        fx.id,
        fx.version,
        fx.domain.name(),
        fx.doc
    )
}

/// One effect, transition, or generator with every parameter, as `look` with `effect` lists it.
pub fn fx_reference(fx: &FxDef) -> String {
    let mut out = fx_heading(fx);
    for param in &fx.params {
        writeln!(out, "  - {}", describe(param)).expect("writing to a String cannot fail");
    }
    out
}

fn describe(param: &ParamDef) -> String {
    let mut text = format!("`{}={}`", param.name, print_value(&param.default));
    let mut facts = Vec::new();
    match &param.ty {
        ParamType::Enum(options) => facts.push(options.join("|")),
        ParamType::Track => facts.push("a picture track of the sequence, such as V2".into()),
        ParamType::Sound => facts.push("a sound track of the sequence, such as A1".into()),
        ParamType::Mask => facts.push("one of the clip's masks, by name".into()),
        ParamType::Points => facts.push("points, \"x,y x,y\"".into()),
        ParamType::Moves => facts.push("moves, \"x,y>x,y x,y>x,y>x,y\"".into()),
        ParamType::Features => facts.push("font features, \"tnum -liga salt=2\"".into()),
        ParamType::File(extensions) => facts.push(format!(
            "a file ({}), relative to the project",
            extensions
                .iter()
                .map(|extension| format!(".{extension}"))
                .collect::<Vec<_>>()
                .join(", ")
        )),
        ParamType::Number => {
            if let (Some(min), Some(max)) = (param.min, param.max) {
                facts.push(format!("{}..{}", number(min), number(max)));
            }
        }
        ParamType::Time => {
            facts.push("a time in the clip, such as 12f or 0.5s, or a marker's id".into())
        }
        other => facts.push(other.name().to_owned()),
    }
    if let Some(unit) = &param.unit {
        facts.push(unit.clone());
    }
    if param.animatable {
        facts.push("animatable".into());
    }
    write!(text, " ({})", facts.join(", ")).expect("writing to a String cannot fail");
    if !param.doc.is_empty() {
        write!(text, " {}", param.doc).expect("writing to a String cannot fail");
    }
    text
}

fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_every_catalog_entry() {
        let catalog = Catalog::builtin();
        let text = reference(catalog);
        for fx in catalog.all() {
            let listed = format!("`{}@{}`", fx.id, fx.version);
            assert!(text.contains(&listed), "{}", fx.id);
        }
        assert!(text.contains("`opacity=1` (0..1, animatable) Layer opacity."));
        assert!(text.contains("`blend=normal` (normal|add|multiply"));
        assert!(text.contains("`gain=0` (-96..24, dB, animatable)"));
        assert!(text.contains("`kernel.fx@1`"));
        assert!(text.contains("`kernel.transition@1`"));
        assert!(text.contains("map|blur|unsharp|bloom|bokeh|sdf_outline|surface"));
        for aov in ["`depth`", "`normal`", "`velocity`", "`ids`"] {
            assert!(text.contains(aov), "missing AOV {aov}");
        }
        assert!(!text.contains("## Looks"));
        assert!(!text.contains("## Restoration & raster effects"));
        assert!(!text.contains("color.basic"));
        assert!(text.len() < 24 * 1024, "{}", text.len());
    }

    #[test]
    fn compact_reference_keeps_grammar_and_shrinks_catalog() {
        let catalog = Catalog::builtin();
        let full = reference(catalog);
        let compact = reference_compact(catalog);
        assert!(compact.contains("# Gauge edit script"));
        assert!(compact.contains("`kernel.fx@1`"));
        assert!(compact.contains("`kernel.transition@1`"));
        assert!(compact.contains("`title@1`"));
        assert!(compact.contains("`mesh@1`"));
        assert!(compact.contains("gauge://reference"));
        assert!(
            compact.len() * 2 < full.len(),
            "compact ({}) should be less than half of full ({})",
            compact.len(),
            full.len()
        );
    }
}
