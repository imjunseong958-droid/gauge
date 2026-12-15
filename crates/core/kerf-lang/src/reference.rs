//! The language reference given to agents.
//!
//! The grammar is fixed text kept beside the parser; every property, effect,
//! transition, and generator comes from the catalog, so the reference never
//! drifts from what the kernel accepts.

use crate::text::{number, print_value};
use kerf_model::{Catalog, Domain, FxDef, FxKind, MarkerColor, ParamDef, ParamType};
use std::fmt::Write as _;

const GRAMMAR: &str = r#"# Kerf edit script

A project is a `.kerf` document. A script changes it: one operation a
line, in order, all or none.

## Times
- Positions are sequence timecode (`01:00:04:12`, drop-frame `01:00:04;12`)
  or offsets from the sequence start (`96f`, `4.5s`), or anchors: `end` (the
  sequence's), `c3.start`, `c3.end`, a marker's id (`beat1`, or
  `beat1.end` past its duration), or `c3@<media timecode>`, where clip c3
  plays that media position. Each takes an optional amount, such as
  `at=c3.end`, `to=c3.start-6f`, `at=beat1+2f`, or `at=c3@00:12:04:10`.
  Prefer anchors to timecode.
- Source positions (`src=`, `out=`) are media timecode or offsets from the
  media's first frame, or a phrase a transcript heard (`src="so we
  closed"`): an in point where it starts, an out point where it ends.
- Durations: `00:00:02:12`, `60f`, or `2.5s`. Amounts: `+12f`, `-6f`, `-0.5s`.
  Seconds round to a frame.
- Keyframes (clip time): `opacity={0f:0 12f:1:ease}` (linear, hold, ease-in,
  ease-out, ease, or `0.2,0.8,0.4,1`). Expr `(t*90)`: `pi sin cos abs floor min max noise exp pow sqrt clamp fract mod sign step smoothstep lerp spring beat pulse` + `audio/bass/mid/high/onset(A1[,dt])`.
- `set c2 parent=c1` moves `c2` with `c1`, which `gen=null@1` is for. Only `set` writes it.
  Its `z`, `rotate_x`, and `rotate_y` take children in depth, a camera, and a light with it, round its middle; a flat child stays flat.
- `retime=flow` on footage draws new frames between its own for slow motion; `retime=blend` fades.
- `rect=`, `ellipse=`, and `points=` on a mask animate: `rect={0f:0,0,0.2,0.2 24f:0.5,0,0.7,0.2:ease}`,
  `points={0f:0,0;0.5,0;0.5,0.5 24f:0.1,0;0.6,0;0.6,0.5}`, corners one for one. A third number on a corner, `0.5,0,12`, softens its edge by that many pixels.
- `angle=V2` on a clip of a nested sequence shows or plays that track alone; `angle=""` undoes it. With none every
  track shows, the highest on top: each part of a multicam wants its own.
- `gen=shape@1 align=left scale_x={0f:0 9f:1}` grows from `x` (`fill_line=0.28cell`); `gen=particles@1 rate=200 life=2 gravity=0.5` emits from center; `title` `weight=900` picks face, `reveal={0f:0 24f:1} reveal_by=word` reveals piece by piece.
- `three_d=true z=0.5 rotate_y=30` places a clip in depth, under `gen=camera@1` and `gen=light@1`. Adjacent 3D tracks draw far to near, cut where they cross.
- Macros: `let`, `for i in 0..4 ... end` (`${i*24f}`), `grid`, `pills ... end`.

## Versions
Effects, transitions, and generators are listed below as `id@version`.
Documents keep the version an edit used; omit it for the current one.

## Operations
```
use <sequence>  choose a sequence
insert <content> at=<pos> dur=<dur>|out=<src> on=<track>[,<track>] [as=<id>[,<id>]] [name="…"] [<prop>=<value> …]
    open time on every unlocked track; several tracks get linked clips
overwrite <same as insert>  replace the range on the target tracks: lays a clip over others, where insert pushes them along
    <content> is media=<id> [src=<src>] [speed=<speed>] | seq=<id> [src=<src>] | gen=<generator> | caption="…"
delete <clip> …  remove clips and linked partners, leaving gaps
ripple-delete <clip> …  remove and close the gap on every unlocked track
lift from=<pos> to=<pos> [tracks=…]  clear a range, leaving a gap
extract from=<pos> to=<pos> [tracks=…]  cut a range out and close it
lift|extract <clip> said="…"  ·  extract <clip> pause="…"  [leave=<dur>]
    take its words out, or the pause after them down to leave (0.25s)
trim <clip> in|out <amount>|to=<pos>|src=<src> [ripple]
    src= puts the edge on that source position
roll <clip> <amount>|to=<pos> [alone]  move the cut after the clip; alone: its track's only, a J/L cut
slip <clip> <amount>  other source frames in the same place
slide <clip> <amount>|to=<pos>  move a clip between its neighbors
split <clip> at=<pos> [as=<id>]
blade at=<pos> [tracks=…]  split every clip crossing a point
move <clip> [on=<track>] [at=<pos>|by=<amount>]
set <clip> <prop>=<value> … [name="…"] [enabled=false] [caption="…"] [role=shell|plate] [reset=<prop>,…]
speed <clip> <speed>  2, 0.5, -1 for reverse, or {0f:1 24f:1/4} to change over the clip, with no overshoot; keeps the source range
fx <clip> add <effect> [at=<n>] [<param>=<value> …]
fx <clip> set <n|effect> [enabled=…] [reset=…] [<param>=<value> …]
fx <clip> remove <n|effect>  ·  fx <clip> move <n|effect> to=<n>
mask <clip> add <name> rect=L,T,R,B|ellipse=X,Y,RX,RY|points="x,y[,soft] …" [closed=false] [mode=…] [inverted=true] [feather=<px>] [opacity=<0-1>] [expansion=<px>] [at=<n>]
    a picture clip's mask, in fractions of its picture (0,0 top left)
mask <clip> set <name> [outline] [mode=…] [inverted=…] [reset=…] [<prop>=<value> …]  ·  mask <clip> remove <name>
transition add from=<clip> to=<clip> fx=<transition> dur=<dur> [align=center|start|end] [as=<id>] [<param>=<value> …]
transition set <id> [dur=…] [align=…] [<param>=<value> …]  ·  transition remove <id>
marker add at=<pos> [dur=<dur>] [name="…"] [color=<color>] [note="…"] [as=<id>]
marker set <id> …  ·  marker remove <id>
captions <clip> on=<subtitle track> [words=<n>]
    caption what the clip says, timed to its speech, from its media's transcript,
    up to <n> words a line (4)
link <clip> <clip> … [as=<group>]  ·  unlink <clip> …
attach <clip> … to=<clip>  ·  detach <clip> …
    a title follows its shot, music the first clip, `at=c2.start+12f` in a document:
    a move, slide, or ripple of that clip takes it along, and ripples pass under it uncut
track add <id> video|audio|subtitle [before=<track>|after=<track>] [name="…"] [locked=true] [solo=true] [gain=…] [pan=…]
bus add <id> [to=<bus>] [name="…"] [gain=…] [pan=…]  ·  bus set <id> …  ·  bus remove <id>
bus fx <id> add <effect> [<param>=<value> …]  ·  bus fx <id> set|remove <n|effect>
bus send <id> set <bus> level=<val> [pre=true]  ·  bus send <id> remove <bus>  ·  bus send <id> clear
track set <id> [bus=<id>] [name=…] [enabled=…] [locked=…] [muted=…] [solo=…] [gain=…] [pan=…] [reset=…]  ·  track remove <id>
track fx <id> add <effect> [<param>=<value> …]  ·  track fx <id> set|remove <n|effect>
track send <id> set <bus> level=<val> [pre=true]  ·  track send <id> remove <bus>  ·  track send <id> clear
media add <id> path="…" rate=<fps> dur=<dur> [tc=<tc>] [video=WxH [alpha=true]] [audio=<n>ch@<hz>] [reel="…"]
media replace <id> <same as media add>
    swap an id's file; clips keep timing and must fit; an answered .kpb2 is footage
media relink <id> path="…"  ·  media remove <id>
media sync m2 with=m1@1.5s  m2 recorded what m1 did, 1.5s into it
sequence add <id> rate=<fps> size=WxH [name="…"] [start=<tc>] [color=rec2100-pq|rec2100-hlg] [metres=<metres per frame height>]  ·  sequence set|remove <id> … (metres=none unsays it)
tempo bpm=<bpm> | tempo points={<beat>:<bpm> …} | tempo remove
warp knots={<obs>-><world>[@linear|@hold|@ease_in|@ease_out|@smoothstep] …} [before=…] [after=…] | warp bullet_time … | warp rewind … | warp compose … | warp remove
world set|remove  a sequence's 4D world, lines under it as its document `world`; role=shell|plate: env mesh
```

`snap=pause|cut|beat|onset [within=<amount>]` (0.5s) on trim, roll, split, blade, insert, overwrite, and
lift|extract <clip> snaps to a pause, cut, musical beat, or sound onset.

`shape.outline@1` adds an outline to a `gen=shape` clip, in order, by `mode` (add, subtract,
intersect, difference), with the shape's own numbers and `x`, `y`, `rotation`.

A media Kerf or a model makes has its steps under its line, written by `step` lines after `media add`: `render <sequence> {name}
[size=WxH] [rate=<fps>] [pass=ids|depth|relative|normals|motion|clay|cue] [matte=<clip>] [only=filmed]` (Kerf draws a guide, no sound, at a model's
size and rate; `pass=depth`, `ids`, `clay`, `cue`; `{x.kpb2}`: Posterior v2 packets, `[policy=<mode>] [preserve=<precision>]`),
`generate model=<name> prompt="…" [guide=|guide_<name>=|first=|last=|ref=<file>[@first|@last|@<n>f|@<s>s]]
[signal=<clip>] [moves=<clip>] [cast=<name>] [style=<name>] [seconds=<n>] [size=WxH] [seed=<n>] [out={name}]`, or `join {part} … {name}`. `cast=`/`style=` name
one of `look`'s `cast`/`styles`. A guide says where, the prompts what (a clip's too), and a signal when: a `gen=signal@1`
clip whose `value={0f:0 12f:1}` the model is handed by frame; `moves=` hands it a clip's box a frame. `{out}` is the media's file, the last
step's; another `{name}` one step makes and a later reads. Files are named from the project folder. No step names a program.

```
step <media> add [<n>] <step>  ·  step <media> remove <n>
step <media> set <n> <step>  ·  step <media> set <n> <name>=<value> …
    names of step <n>: seed=8; one given twice (ref=) takes each; <name>="" takes it off
```

`make` runs them. Each making is a take: `look` with `media` lists each with the `media replace` line that chooses it.

Masks combine in order by `mode` (add, subtract, intersect, lighten,
darken, difference); `mode=none` cuts nothing and leaves a path.
Linked clips (a picture and its sound) move, trim, split, slip, and delete together.
Ripple edits act on every unlocked track so sync holds; lock one
to leave it out. An edit that would cut through another track's clip is
refused, naming it.
"#;

const COMPACT_GRAMMAR: &str = r#"# Kerf edit script

One operation per line, in order, all or none. Full grammar & docs: `kerf://reference` or `observe(op="catalog", help="reference")`.

- Positions: timecode (`01:00:04:12`), offset (`96f`, `4.5s`), or anchor (`end`, `c3.start`, `c3.end`, `beat1`, `c3@00:12:04:10`) + optional `±delta`.
- Keyframes: `{0f:0 12f:1:ease}` (`linear|hold|ease-in|ease-out|ease|x1,y1,x2,y2`); expr `(t*90)` with math + `audio/bass/mid/high/onset(A1[,dt])`.
- 3D/4D: `three_d=true z=0.5 rotate_y=30` under `gen=camera@1` and `gen=light@1`; `parent=c1`; `retime=flow|blend`; macros `let`, `for`, `grid`, `pills`.
- Commands: `use`, `insert`/`overwrite` (`media=|seq=|gen=|caption=`), `delete`, `ripple-delete`, `lift`, `extract`, `trim`, `roll`, `slip`, `slide`, `split`, `blade`, `move`, `set`, `speed`, `fx <c> add|set|remove|move`, `mask <c> add|set|remove`, `transition add|set|remove`, `marker add|set|remove`, `captions`, `link`/`unlink`, `attach`/`detach`, `track add|set|remove|fx|send`, `bus add|set|remove|fx|send`, `media add|replace|relink|remove|sync`, `sequence add|set|remove`, `tempo`, `warp`, `world set|remove`, `step`.
"#;

/// Compact Turn-0 language reference for agents: keeps the edit script summary,
/// core clip properties, 3D/4D generators, audio DSP, and unified `kernel.fx@1` /
/// `kernel.transition@1` surface inline while directing full parameter docs to
/// `observe(op="catalog", effect="...")` or `kerf://reference`.
pub fn reference_compact(catalog: &Catalog) -> String {
    let mut out = String::from(COMPACT_GRAMMAR);
    let colors: Vec<&str> = MarkerColor::ALL.iter().map(|c| c.name()).collect();
    writeln!(out, "\nMarker colors: {}.", colors.join(", "))
        .expect("writing to a String cannot fail");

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
            "\n## {} clip properties\n{}{extra}",
            capitalized(domain.name()),
            names.join(", ")
        )
        .expect("writing to a String cannot fail");
    }

    writeln!(
        out,
        "\n## Unified programmable kernels (DSL guide: `observe(op=\"catalog\", help=\"kernel\")`)\n\
         - `kernel.fx@1` (video): `op=map|blur|unsharp|bloom|bokeh|sdf_outline|surface|lut`, `stdlib`, `code`, `aux`, `file`, `p0..p7`, `c0`, `c1`, `mix`. `map` reads optional external track `aux` (`sample(aux, uv)`) and 3D AOVs (`depth`, `normal`, `velocity`, `ids`); `surface` shades `gen=mesh@1`; `lut` applies `.cube`/`.3dl` `file` (`p0=1` linear).\n\
         - `kernel.transition@1` (video): `stdlib=transition.dissolve`, `code`, `p0..p7`, `c0`, `c1` mixing `a`, `b`, and progress `u`."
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
        .filter(|fx| fx.kind == FxKind::Generator && fx.id != kerf_model::SHAPE_OUTLINE)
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
    let colors: Vec<&str> = MarkerColor::ALL.iter().map(|c| c.name()).collect();
    writeln!(out, "\nMarker colors: {}.", colors.join(", "))
        .expect("writing to a String cannot fail");
    for domain in [Domain::Video, Domain::Audio] {
        writeln!(out, "\n## {} clip properties", capitalized(domain.name()))
            .expect("writing to a String cannot fail");
        for param in catalog.props(domain) {
            writeln!(out, "- {}", describe(param)).expect("writing to a String cannot fail");
        }
    }

    writeln!(out, "\n{UNIFIED_KERNELS}").expect("writing to a String cannot fail");
    for id in ["kernel.fx", "kernel.transition"] {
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
            kerf_model::kernel_stdlib::KernelStdlibKind::Optics,
        ),
        (
            "Effects (`kernel.fx@1`)",
            kerf_model::kernel_stdlib::KernelStdlibKind::Effect,
        ),
        (
            "Surface (`kernel.fx@1 op=surface` on `gen=mesh@1`)",
            kerf_model::kernel_stdlib::KernelStdlibKind::Surface,
        ),
        (
            "Transitions (`kernel.transition@1`)",
            kerf_model::kernel_stdlib::KernelStdlibKind::Transition,
        ),
    ] {
        let ids: Vec<String> = kerf_model::kernel_stdlib::ALL
            .iter()
            .filter(|e| e.kind == kind)
            .map(|e| format!("`{}`", e.id))
            .collect();
        writeln!(out, "- {heading}: {}", ids.join(", ")).expect("writing to a String cannot fail");
    }

    writeln!(out, "\n## 3D/4D generators").expect("writing to a String cannot fail");
    for fx in catalog
        .all()
        .filter(|fx| fx.kind == FxKind::Generator && fx.id != kerf_model::SHAPE_OUTLINE)
    {
        out.push_str(&fx_listed(fx));
    }
    out
}

const UNIFIED_KERNELS: &str = "## Unified programmable kernels
All visual effects and video transitions run through `kernel.fx@1` and `kernel.transition@1`:
- `kernel.fx@1` provides the 8-operator basis via `op`: `map` (E-Graph-fused 2D Kernel DSL reading color, optional `aux` track, plus 3D `depth`, `normal`, `velocity`, `ids` AOVs), `blur`, `unsharp`, `bloom`, `bokeh`, `sdf_outline`, `surface` (3D manifold DSL on `gen=mesh@1`), and `lut` (`.cube`/`.3dl` 3D LUT via `file`; `p0=1` linear).
- `kernel.transition@1` mixes outgoing `a` and incoming `b` by progress `u` (0..1) using `stdlib` (default `transition.dissolve`) or inline `code`.";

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
    ("audio.compressor", &[]),
    ("audio.delay", &[]),
    ("audio.denoise", &[]),
    ("audio.foley", &[]),
    ("audio.gate", &[]),
    ("audio.kernel", &[]),
    ("audio.midi", &[]),
    ("audio.plugin", &[]),
    ("audio.sfx", &[]),
    ("audio.world_mic", &[]),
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
        assert!(compact.contains("# Kerf edit script"));
        assert!(compact.contains("`kernel.fx@1`"));
        assert!(compact.contains("`kernel.transition@1`"));
        assert!(compact.contains("`title@1`"));
        assert!(compact.contains("`mesh@1`"));
        assert!(compact.contains("kerf://reference"));
        assert!(
            compact.len() * 2 < full.len(),
            "compact ({}) should be less than half of full ({})",
            compact.len(),
            full.len()
        );
    }
}
