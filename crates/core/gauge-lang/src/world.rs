//! A sequence's world block ([`gauge_model::world`]) as a document and a script write it.
//!
//! ```text
//! sequence main rate=30 size=1280x720
//!   world seconds=2.5 lights=key,fill objects=stage,hero
//!     camera t=0 x=0 y=0 z=0 pan=0 tilt=0 roll=0 fov=40
//!     light sh_amb kind=ambient at=0,0,0 color=#d8e4f5 intensity=0.45 shadow=0
//!     object hero retime=2,0.1 parent=stage mid=0.4,-0.1,2
//!       key t=0 at=0.4,-0.1,2 turn=0,0,0 q=0,0,0,1
//!       has roughness=0.3 visible=false title_text="Hello"
//!       said roughness=none visible=true title_text="Hello"
//!   track V1 video
//! ```
//!
//! Places (`at`, `mid`, `min`, `max`) are in the world's own units, heights of the frame from
//! its middle with +x right, +y down and +z in ([`gauge_model::world`]). A `camera` key is the
//! numbers a camera clip writes, `x` in widths: it is the camera clip as it was before an edit
//! moved it, and is kept exactly as that clip had it.
//!
//! Its lines go under the sequence's line, before its tracks. Each number is written whole, as
//! the shortest decimal that reads back as the same number. A value an object `has` or `said`
//! is `none`, `true`, `false`, a number, or quoted text, which is always quoted.

mod physics;

use crate::lex::{Arg, Atom, Line};
use crate::text::{number, quote, Fields};
use gauge_model::world::{
    AutoLight, Entity, LensKey, LightSaid, ObserverCut, OutputGraph, OutputKernelOp, OutputOverlay,
    OverlayKind, PoseKey, Said,
};
use gauge_model::{Diagnostic, Id, World};
use physics::{print_physics, read_physics_entry, read_physics_header};
use std::collections::BTreeMap;
use std::fmt::Write as _;

type Step<T = ()> = Result<T, Diagnostic>;

/// Write `world`'s lines, its own line `depth` levels in.
pub(crate) fn print_world(out: &mut String, world: &World, depth: usize) {
    let pad = |depth: usize| "  ".repeat(depth);
    out.push_str(&pad(depth));
    out.push_str("world");
    out.push_str(&header_fields(world));
    out.push('\n');
    for key in &world.base_camera {
        writeln!(
            out,
            "{}camera t={} x={} y={} z={} pan={} tilt={} roll={} fov={}",
            pad(depth + 1),
            number(key.t),
            number(key.x),
            number(key.y),
            number(key.z),
            number(key.pan),
            number(key.tilt),
            number(key.roll),
            number(key.fov)
        )
        .expect("writing to a String cannot fail");
    }
    for light in &world.auto_lights {
        write!(out, "{}light {}", pad(depth + 1), light.id)
            .expect("writing to a String cannot fail");
        if let Some(said) = &light.said {
            write!(
                out,
                " kind={} at={} color={} intensity={} shadow={}",
                name(&said.kind),
                numbers(&said.at),
                name(&said.color),
                number(said.intensity),
                number(said.shadow)
            )
            .expect("writing to a String cannot fail");
            if let Some(size) = said.size {
                write!(out, " size={}", number(size)).expect("writing to a String cannot fail");
            }
            if let Some(image) = &said.image {
                write!(out, " image={}", quote(image)).expect("writing to a String cannot fail");
            }
            match &said.sh {
                Some(sh) if sh.is_empty() => out.push_str(" sh=\"\""),
                Some(sh) => {
                    write!(out, " sh={}", numbers(sh)).expect("writing to a String cannot fail");
                }
                None => {}
            }
        }
        out.push('\n');
    }
    for entity in &world.entities {
        write!(out, "{}object {}", pad(depth + 1), entity.id)
            .expect("writing to a String cannot fail");
        if let Some(retime) = &entity.retime {
            write!(out, " retime={}", numbers(retime)).expect("writing to a String cannot fail");
        }
        match &entity.parent {
            Some(Some(parent)) => {
                write!(out, " parent={parent}").expect("writing to a String cannot fail");
            }
            Some(None) => out.push_str(" parent=\"\""),
            None => {}
        }
        for (key, place) in [
            ("mid", &entity.mid),
            ("min", &entity.min),
            ("max", &entity.max),
        ] {
            if let Some(place) = place {
                write!(out, " {key}={}", numbers(place)).expect("writing to a String cannot fail");
            }
        }
        out.push('\n');
        for key in &entity.base {
            write!(
                out,
                "{}key t={} at={}",
                pad(depth + 2),
                number(key.t),
                numbers(&key.at)
            )
            .expect("writing to a String cannot fail");
            if let Some(turn) = &key.turn {
                write!(out, " turn={}", numbers(turn)).expect("writing to a String cannot fail");
            }
            if let Some(q) = &key.q {
                write!(out, " q={}", numbers(q)).expect("writing to a String cannot fail");
            }
            out.push('\n');
        }
        for (head, values) in [("has", &entity.has), ("said", &entity.said)] {
            if values.is_empty() {
                continue;
            }
            write!(out, "{}{head}", pad(depth + 2)).expect("writing to a String cannot fail");
            for (name, value) in values {
                write!(out, " {name}={}", said_text(value))
                    .expect("writing to a String cannot fail");
            }
            out.push('\n');
        }
    }
    if let Some(physics) = world.physics.as_deref() {
        print_physics(out, physics, depth + 1);
    }
    if let Some(output) = world.output.as_deref() {
        print_output(out, output, depth + 1);
    }
}

/// The script command that gives a sequence `world`: `world set`, with the lines of the world
/// under it as a document has them, or `world remove`.
pub(crate) fn print_world_command(world: Option<&World>) -> String {
    let Some(world) = world else {
        return "world remove".to_owned();
    };
    let mut out = String::new();
    print_world(&mut out, world, 0);
    out.pop();
    out.replacen("world", "world set", 1)
}

/// The world a script's `world set` line and the lines under it give: the line's fields from
/// positional `from` on, which are none, and `body`, each line of which is deeper than it.
pub(crate) fn read_world(line: &Line, from: usize, body: &[Line]) -> Step<World> {
    let mut world = read_header(line, from)?;
    let mut reader = Body::default();
    for under in body {
        reader.line(&mut world, under, under.depth - line.depth)?;
    }
    Ok(world)
}

/// The fields of a `world` line after its word, each with a space before it.
fn header_fields(world: &World) -> String {
    let mut out = String::new();
    if !world.frame.is_metric_y_up() {
        write!(out, " frame={}", world.frame.id()).expect("writing to a String cannot fail");
    }
    if let Some(strata) = world.clock_strata.as_deref() {
        if let Some(micro) = strata.micro_hz {
            write!(
                out,
                " strata={},{},{},{}",
                strata.optical_hz, strata.macro_hz, strata.acoustic_hz, micro
            )
            .expect("writing to a String cannot fail");
        } else {
            write!(
                out,
                " strata={},{},{}",
                strata.optical_hz, strata.macro_hz, strata.acoustic_hz
            )
            .expect("writing to a String cannot fail");
        }
    }
    if let Some(fps) = world.fps {
        write!(out, " fps={}", number(fps)).expect("writing to a String cannot fail");
    }
    if let Some(seconds) = world.seconds {
        write!(out, " seconds={}", number(seconds)).expect("writing to a String cannot fail");
    }
    for (key, ids) in [
        ("lights", &world.light_order),
        ("objects", &world.object_order),
    ] {
        if !ids.is_empty() {
            let ids: Vec<&str> = ids.iter().map(Id::as_str).collect();
            write!(out, " {key}={}", ids.join(",")).expect("writing to a String cannot fail");
        }
    }
    out
}

/// A light's kind or color: bare where it is a plain name, as `point`, and quoted where it
/// is anything else, as `"#ffffff"`.
fn name(text: &str) -> String {
    let plain = text
        .bytes()
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
    if plain {
        text.to_owned()
    } else {
        quote(text)
    }
}

fn numbers(values: &[f64]) -> String {
    values
        .iter()
        .map(|value| number(*value))
        .collect::<Vec<_>>()
        .join(",")
}

fn said_text(value: &Said) -> String {
    match value {
        Said::None => "none".to_owned(),
        Said::Bool(flag) => flag.to_string(),
        Said::Number(value) => number(*value),
        Said::Text(text) => quote(text),
    }
}

fn read_frame(text: &str) -> Result<gauge_model::world::SpatialFrame, String> {
    gauge_model::world::SpatialFrame::from_id(text).ok_or_else(|| {
        format!("`{text}` is not a world frame (expected `metric_y_up` or `legacy_y_down`)")
    })
}

fn read_strata(text: &str) -> Result<gauge_model::world::MultirateClockStrata, String> {
    let parts: Vec<u32> = text
        .split(',')
        .map(|p| {
            p.parse::<u32>()
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("`{p}` is not a positive Hz integer"))
        })
        .collect::<Result<_, _>>()?;
    match parts.as_slice() {
        [optical_hz, macro_hz, acoustic_hz] => Ok(gauge_model::world::MultirateClockStrata {
            optical_hz: *optical_hz,
            macro_hz: *macro_hz,
            acoustic_hz: *acoustic_hz,
            micro_hz: None,
        }),
        [optical_hz, macro_hz, acoustic_hz, micro_hz] => {
            Ok(gauge_model::world::MultirateClockStrata {
                optical_hz: *optical_hz,
                macro_hz: *macro_hz,
                acoustic_hz: *acoustic_hz,
                micro_hz: Some(*micro_hz),
            })
        }
        _ => Err(format!(
            "`{text}` must be `optical,macro,acoustic` or `optical,macro,acoustic,micro` Hz"
        )),
    }
}

/// A world's own line: `world` and its fields, from positional `from` on, which are none.
pub(crate) fn read_header(line: &Line, from: usize) -> Step<World> {
    let mut fields = Fields::new(line)?;
    let world = World {
        frame: fields.take_with("frame", read_frame)?.unwrap_or_default(),
        clock_strata: fields.take_with("strata", read_strata)?.map(Box::new),
        fps: fields.take_with("fps", read_number)?,
        seconds: fields.take_with("seconds", read_number)?,
        light_order: fields.take_ids("lights")?.unwrap_or_default(),
        object_order: fields.take_ids("objects")?.unwrap_or_default(),
        ..World::default()
    };
    fields.finish(from)?;
    Ok(world)
}

/// What a world reads of the lines under its own: `camera`, `light`, `object`, `physics`, and
/// `output` one level down, and their nested entries two levels down.
#[derive(Default)]
pub(crate) struct Body {
    /// The object the lines two levels down are of.
    object: Option<usize>,
    /// Whether lines two levels down belong to the `physics` block.
    in_physics: bool,
    /// Whether lines two levels down belong to the Layer-E `output` block.
    in_output: bool,
    /// Whether that object's `has` and its `said` line have been read: each is one line.
    has: bool,
    said: bool,
}

impl Body {
    /// Read `line`, `below` levels under the world's own line, into `world`.
    pub(crate) fn line(&mut self, world: &mut World, line: &Line, below: usize) -> Step {
        let fields = Fields::new(line)?;
        let head = fields.word(0, "what the world keeps")?;
        match (below, head) {
            (1, "camera") => {
                (self.object, self.in_physics, self.in_output) = (None, false, false);
                world.base_camera.push(read_camera(fields)?);
                Ok(())
            }
            (1, "light") => {
                (self.object, self.in_physics, self.in_output) = (None, false, false);
                world.auto_lights.push(read_light(fields)?);
                Ok(())
            }
            (1, "object") => {
                world.entities.push(read_object(fields)?);
                (self.object, self.in_physics, self.in_output) =
                    (Some(world.entities.len() - 1), false, false);
                (self.has, self.said) = (false, false);
                Ok(())
            }
            (1, "physics") => {
                (self.object, self.in_physics, self.in_output) = (None, true, false);
                world.physics = Some(Box::new(read_physics_header(fields)?));
                Ok(())
            }
            (1, "output") => {
                (self.object, self.in_physics, self.in_output) = (None, false, true);
                fields.finish(1)?;
                world.output = Some(Box::new(OutputGraph::default()));
                Ok(())
            }
            (1, other) => Err(line.error(
                1,
                format!(
                    "under a world come camera, light, object, physics, and output, not `{other}`"
                ),
            )),
            (2, word) if self.in_physics => {
                let phys = world.physics.get_or_insert_with(Default::default);
                read_physics_entry(phys, word, fields)
            }
            (2, word) if self.in_output => {
                let output = world.output.get_or_insert_with(Default::default);
                read_output_entry(output, word, fields)
            }
            (2, word) => {
                let Some(entity) = self.object.and_then(|at| world.entities.get_mut(at)) else {
                    return Err(line.error(1, "key, has, and said lines belong under an object"));
                };
                match word {
                    "key" => entity.base.push(read_key(fields)?),
                    "has" | "said" => {
                        let read = if word == "has" {
                            &mut self.has
                        } else {
                            &mut self.said
                        };
                        if std::mem::replace(read, true) {
                            return Err(line.error(
                                1,
                                format!(
                                    "`{}` has one `{word}` line: write all its values on it",
                                    entity.id
                                ),
                            ));
                        }
                        let values = read_saids(line)?;
                        if word == "has" {
                            entity.has = values;
                        } else {
                            entity.said = values;
                        }
                    }
                    other => {
                        return Err(line.error(
                            1,
                            format!("under an object come key, has, and said, not `{other}`"),
                        ))
                    }
                }
                Ok(())
            }
            _ => Err(line.error(1, "too deeply indented")),
        }
    }
}

fn print_output(out: &mut String, output: &OutputGraph, depth: usize) {
    let (p1, p2) = ("  ".repeat(depth), "  ".repeat(depth + 1));
    let _ = writeln!(out, "{p1}output");
    for c in &output.cuts {
        let _ = write!(
            out,
            "{p2}cut {} observer={} out={} dur={} world={}",
            name(&c.id),
            name(&c.observer_id),
            c.out_start_flicks,
            c.duration_flicks,
            c.world_start_flicks
        );
        if (c.time_scale - 1.0).abs() > 0.0 {
            let _ = write!(out, " scale={}", number(c.time_scale));
        }
        if let Some(tr) = &c.transition {
            let _ = write!(out, " transition={}", name(tr));
        }
        if c.transition_flicks != 0 {
            let _ = write!(out, " trans_dur={}", c.transition_flicks);
        }
        out.push('\n');
    }
    for (kw, ops) in [
        ("optical_op", &output.optical_ops),
        ("audio_op", &output.audio_ops),
    ] {
        for op in ops {
            let _ = write!(out, "{p2}{kw} {} kind={}", name(&op.id), name(&op.kind));
            if let Some(asset) = &op.asset_path {
                let _ = write!(out, " asset={}", quote(asset));
            }
            if !op.enabled {
                let _ = write!(out, " enabled=false");
            }
            if !op.params.is_empty() {
                let pj = serde_json::to_string(&op.params).unwrap_or_else(|_| "{}".to_owned());
                let _ = write!(out, " params={}", quote(&pj));
            }
            out.push('\n');
        }
    }
    for ov in &output.overlays {
        let _ = write!(
            out,
            "{p2}overlay {} kind={} start={} dur={} rect={}",
            name(&ov.id),
            ov.kind.id(),
            ov.start_flicks,
            ov.duration_flicks,
            numbers(&ov.rect_norm)
        );
        if (ov.opacity - 1.0).abs() > 0.0 {
            let _ = write!(out, " opacity={}", number(ov.opacity));
        }
        if let Some(text) = &ov.text {
            let _ = write!(out, " text={}", quote(text));
        }
        if let Some(asset) = &ov.asset_path {
            let _ = write!(out, " asset={}", quote(asset));
        }
        if !ov.style.is_empty() {
            let sj = serde_json::to_string(&ov.style).unwrap_or_else(|_| "{}".to_owned());
            let _ = write!(out, " style={}", quote(&sj));
        }
        out.push('\n');
    }
}

fn read_output_entry(output: &mut OutputGraph, word: &str, mut f: Fields<'_>) -> Step {
    let line = f.line();
    let id = f.word(1, "an output entry id")?.to_owned();
    let parse_i64 = |text: &str| {
        text.parse::<i64>()
            .map_err(|_| format!("`{text}` is not an integer"))
    };
    match word {
        "cut" => {
            let observer_id = f
                .take_text("observer")?
                .ok_or_else(|| line.error(1, "cut requires `observer=`"))?
                .to_owned();
            let out_start_flicks = f.take_with("out", parse_i64)?.unwrap_or(0);
            let duration_flicks = f
                .take_with("dur", parse_i64)?
                .ok_or_else(|| line.error(1, "cut requires `dur=`"))?;
            let world_start_flicks = f.take_with("world", parse_i64)?.unwrap_or(0);
            let time_scale = f.take_with("scale", read_number)?.unwrap_or(1.0);
            let transition = f.take_text("transition")?.map(str::to_owned);
            let transition_flicks = f.take_with("trans_dur", parse_i64)?.unwrap_or(0);
            f.finish(2)?;
            output.cuts.push(ObserverCut {
                id,
                observer_id,
                out_start_flicks,
                duration_flicks,
                world_start_flicks,
                time_scale,
                transition,
                transition_flicks,
            });
        }
        "optical_op" | "audio_op" => {
            let kind = f
                .take_text("kind")?
                .ok_or_else(|| line.error(1, format!("{word} requires `kind=`")))?
                .to_owned();
            let asset_path = f.take_text("asset")?.map(str::to_owned);
            let enabled = f.take_text("enabled")?.is_none_or(|s| s != "false");
            let params: BTreeMap<String, f64> = match f.take_text("params")? {
                Some(raw) => serde_json::from_str(raw)
                    .map_err(|e| line.error(1, format!("invalid output params JSON: {e}")))?,
                None => BTreeMap::new(),
            };
            f.finish(2)?;
            let op = OutputKernelOp {
                id,
                kind,
                params,
                asset_path,
                enabled,
            };
            if word == "optical_op" {
                output.optical_ops.push(op);
            } else {
                output.audio_ops.push(op);
            }
        }
        "overlay" => {
            let ks = f.take_text("kind")?.unwrap_or("title");
            let kind = OverlayKind::from_id(ks)
                .ok_or_else(|| line.error(1, format!("unknown overlay kind `{ks}`")))?;
            let start_flicks = f.take_with("start", parse_i64)?.unwrap_or(0);
            let duration_flicks = f
                .take_with("dur", parse_i64)?
                .ok_or_else(|| line.error(1, "overlay requires `dur=`"))?;
            let rect_norm = f
                .take_with("rect", places::<4>)?
                .unwrap_or([0.0, 0.0, 1.0, 1.0]);
            let opacity = f.take_with("opacity", read_number)?.unwrap_or(1.0);
            let text = f.take_text("text")?.map(str::to_owned);
            let asset_path = f.take_text("asset")?.map(str::to_owned);
            let style: BTreeMap<String, String> = match f.take_text("style")? {
                Some(raw) => serde_json::from_str(raw)
                    .map_err(|e| line.error(1, format!("invalid overlay style JSON: {e}")))?,
                None => BTreeMap::new(),
            };
            f.finish(2)?;
            output.overlays.push(OutputOverlay {
                id,
                kind,
                start_flicks,
                duration_flicks,
                text,
                asset_path,
                rect_norm,
                opacity,
                style,
            });
        }
        other => return Err(line.error(1, format!("unknown output entry `{other}`"))),
    }
    Ok(())
}

fn read_camera(mut fields: Fields<'_>) -> Step<LensKey> {
    let mut take = |key: &'static str| -> Step<f64> {
        let line = fields.line();
        fields
            .take_with(key, read_number)?
            .ok_or_else(|| line.error(1, format!("a camera key says `{key}=`")))
    };
    let key = LensKey {
        t: take("t")?,
        x: take("x")?,
        y: take("y")?,
        z: take("z")?,
        pan: take("pan")?,
        tilt: take("tilt")?,
        roll: take("roll")?,
        fov: take("fov")?,
    };
    fields.finish(1)?;
    Ok(key)
}

fn read_light(mut fields: Fields<'_>) -> Step<AutoLight> {
    let line = fields.line();
    let id = fields.id(1, "a light's clip id")?;
    let said = match fields.take_text("kind")? {
        None => None,
        Some(kind) => {
            let mut need = |key: &'static str| {
                fields
                    .take(key)
                    .ok_or_else(|| line.error(1, format!("a light written in full says `{key}=`")))
            };
            let (at, color, intensity, shadow) = (
                need("at")?,
                need("color")?,
                need("intensity")?,
                need("shadow")?,
            );
            let text = |arg: &Arg| match &arg.value {
                Atom::Word(text) | Atom::Str(text) => Ok(text.clone()),
                Atom::Group(_) => Err(line.error(arg.column, "expected a single value")),
            };
            let at = places::<3>(&text(at)?).map_err(|message| line.error(at.column, message))?;
            let color = text(color)?;
            let intensity = read_number(&text(intensity)?)
                .map_err(|message| line.error(intensity.column, message))?;
            let shadow = read_number(&text(shadow)?)
                .map_err(|message| line.error(shadow.column, message))?;
            Some(LightSaid {
                kind: kind.to_owned(),
                at,
                color,
                intensity,
                shadow,
                size: fields.take_with("size", read_number)?,
                image: fields.take_text("image")?.map(str::to_owned),
                sh: fields.take_with("sh", |text| {
                    if text.is_empty() {
                        Ok(Vec::new())
                    } else {
                        read_numbers(text)
                    }
                })?,
            })
        }
    };
    fields.finish(2)?;
    Ok(AutoLight { id, said })
}

fn read_object(mut fields: Fields<'_>) -> Step<Entity> {
    let mut entity = Entity::new(fields.id(1, "an object's clip id")?);
    entity.retime = fields.take_with("retime", places::<2>)?;
    entity.parent = fields.take_with("parent", |text| {
        if text.is_empty() {
            Ok(None)
        } else {
            Id::new(text).map(Some).map_err(|error| error.to_string())
        }
    })?;
    entity.mid = fields.take_with("mid", places::<3>)?;
    entity.min = fields.take_with("min", places::<3>)?;
    entity.max = fields.take_with("max", places::<3>)?;
    fields.finish(2)?;
    Ok(entity)
}

fn read_key(mut fields: Fields<'_>) -> Step<PoseKey> {
    let line = fields.line();
    let key = PoseKey {
        t: fields
            .take_with("t", read_number)?
            .ok_or_else(|| line.error(1, "a key says when, `t=`"))?,
        at: fields
            .take_with("at", places::<3>)?
            .ok_or_else(|| line.error(1, "a key says where, `at=`"))?,
        turn: fields.take_with("turn", places::<3>)?,
        q: fields.take_with("q", places::<4>)?,
    };
    fields.finish(1)?;
    Ok(key)
}

/// The `name=value` pairs of a `has` or a `said` line, in the order written.
fn read_saids(line: &Line) -> Step<Vec<(String, Said)>> {
    let mut seen = std::collections::HashSet::new();
    line.args
        .iter()
        .skip(1)
        .map(|arg| {
            let Some(name) = &arg.key else {
                return Err(line.error(arg.column, "an object's values are written `name=value`"));
            };
            if !seen.insert(name) {
                return Err(line.error(arg.column, format!("`{name}` is given twice")));
            }
            let value = match &arg.value {
                Atom::Str(text) => Said::Text(text.clone()),
                Atom::Word(word) => match word.as_str() {
                    "none" => Said::None,
                    "true" => Said::Bool(true),
                    "false" => Said::Bool(false),
                    word => Said::Number(read_number(word).map_err(|_| {
                        line.error(
                            arg.column,
                            format!(
                                "`{word}` is none, true, false or a number; text is quoted, \"{word}\""
                            ),
                        )
                    })?),
                },
                Atom::Group(_) => return Err(line.error(arg.column, "expected a single value")),
            };
            Ok((name.clone(), value))
        })
        .collect()
}

fn read_number(text: &str) -> Result<f64, String> {
    text.parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("`{text}` is not a number"))
}

fn read_numbers(text: &str) -> Result<Vec<f64>, String> {
    text.split(',').map(read_number).collect()
}

fn places<const N: usize>(text: &str) -> Result<[f64; N], String> {
    let values = read_numbers(text)?;
    <[f64; N]>::try_from(values.as_slice()).map_err(|_| {
        format!(
            "`{text}` is {N} numbers, written `a,b{}`",
            ",c".repeat(N - 2)
        )
    })
}
