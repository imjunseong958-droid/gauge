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
//!     output
//!       overlay title1 kind=title start=0 dur=705600000 text="Hello"
//! ```
//!
//! Places (`at`, `mid`, `min`, `max`) are in the world's own units, heights of the frame from
//! its middle with +x right, +y down and +z in ([`gauge_model::world`]). A `camera` key holds
//! the lens pose values (`x` in widths).
//!
//! Its lines go under the sequence's line. Each number is written whole, as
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

fn print_output_op_fields(out: &mut String, op: &OutputKernelOp) {
    let _ = write!(out, "{} kind={}", name(&op.id), name(&op.kind));
    if let Some(sub) = &op.op {
        let _ = write!(out, " op={}", name(sub));
    }
    if let Some(code) = &op.code {
        let _ = write!(out, " code={}", quote(code));
    }
    if let Some(aux) = &op.aux {
        let _ = write!(out, " aux={}", name(aux));
    }
    if let Some(asset) = &op.asset_path {
        let _ = write!(out, " asset={}", quote(asset));
    }
    if let Some(start) = op.start_flicks {
        let _ = write!(out, " start={start}");
    }
    if let Some(dur) = op.duration_flicks {
        let _ = write!(out, " dur={dur}");
    }
    if let Some(blend) = &op.blend {
        let _ = write!(out, " blend={}", name(blend));
    }
    if (op.opacity - 1.0).abs() > 0.0 {
        let _ = write!(out, " opacity={}", number(op.opacity));
    }
    if (op.mix - 1.0).abs() > 0.0 {
        let _ = write!(out, " mix={}", number(op.mix));
    }
    if !op.enabled {
        let _ = write!(out, " enabled=false");
    }
    if !op.params.is_empty() {
        let pj = serde_json::to_string(&op.params).unwrap_or_else(|_| "{}".to_owned());
        let _ = write!(out, " params={}", quote(&pj));
    }
}

fn print_cut_fields(out: &mut String, c: &ObserverCut) {
    let _ = write!(
        out,
        "{} observer={} out={} dur={} world={}",
        name(&c.id),
        name(&c.observer_id),
        c.out_start_flicks,
        c.duration_flicks,
        c.world_start_flicks
    );
    if c.layer != 0 {
        let _ = write!(out, " layer={}", c.layer);
    }
    if (c.time_scale - 1.0).abs() > 0.0 {
        let _ = write!(out, " scale={}", number(c.time_scale));
    }
    if let Some(aobs) = &c.audio_observer_id {
        let _ = write!(out, " audio_observer={}", name(aobs));
    }
    if c.audio_offset_flicks != 0 {
        let _ = write!(out, " audio_offset={}", c.audio_offset_flicks);
    }
    if let Some(tr) = &c.transition {
        let _ = write!(out, " transition={}", name(tr));
    }
    if c.transition_flicks != 0 {
        let _ = write!(out, " trans_dur={}", c.transition_flicks);
    }
    if let Some(code) = &c.transition_code {
        let _ = write!(out, " trans_code={}", quote(code));
    }
    if let Some(aux) = &c.transition_aux {
        let _ = write!(out, " trans_aux={}", name(aux));
    }
    if c.transition_align != gauge_model::Align::Center {
        let _ = write!(out, " trans_align={}", c.transition_align.name());
    }
    if let Some(cf) = &c.audio_crossfade {
        let _ = write!(out, " audio_crossfade={}", name(cf));
    }
    if c.rect_norm != [0.0, 0.0, 1.0, 1.0] {
        let _ = write!(out, " rect={}", numbers(&c.rect_norm));
    }
    if let Some(blend) = &c.blend {
        let _ = write!(out, " blend={}", name(blend));
    }
    if (c.opacity - 1.0).abs() > 0.0 {
        let _ = write!(out, " opacity={}", number(c.opacity));
    }
}

fn print_overlay_fields(out: &mut String, ov: &OutputOverlay) {
    let _ = write!(
        out,
        "{} kind={} start={} dur={} rect={}",
        name(&ov.id),
        ov.kind.id(),
        ov.start_flicks,
        ov.duration_flicks,
        numbers(&ov.rect_norm)
    );
    if ov.stage != gauge_model::OverlayStage::PostGrade {
        let _ = write!(out, " stage={}", ov.stage.id());
    }
    if ov.z_order != 0 {
        let _ = write!(out, " z={}", ov.z_order);
    }
    if (ov.opacity - 1.0).abs() > 0.0 {
        let _ = write!(out, " opacity={}", number(ov.opacity));
    }
    if let Some(blend) = &ov.blend {
        let _ = write!(out, " blend={}", name(blend));
    }
    if !ov.enabled {
        let _ = write!(out, " enabled=false");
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
}

fn print_output(out: &mut String, output: &OutputGraph, depth: usize) {
    let (p1, p2) = ("  ".repeat(depth), "  ".repeat(depth + 1));
    let _ = writeln!(out, "{p1}output");
    for c in &output.cuts {
        let _ = write!(out, "{p2}cut ");
        print_cut_fields(out, c);
        out.push('\n');
    }
    for (kw, ops) in [
        ("optical_op", &output.optical_ops),
        ("audio_op", &output.audio_ops),
    ] {
        for op in ops {
            let _ = write!(out, "{p2}{kw} ");
            print_output_op_fields(out, op);
            out.push('\n');
        }
    }
    for ov in &output.overlays {
        let _ = write!(out, "{p2}overlay ");
        print_overlay_fields(out, ov);
        out.push('\n');
    }
    for a in &output.annotations {
        physics::print_annotation(out, a, &p2);
    }
}

/// Script command line for a granular [`gauge_model::OutputEdit`].
pub(crate) fn print_output_command(edit: &gauge_model::OutputEdit) -> String {
    use gauge_model::OutputEdit as E;
    let mut out = String::from("output ");
    match edit {
        E::UpsertCut(c) => {
            out.push_str("cut ");
            print_cut_fields(&mut out, c);
        }
        E::RemoveCut { id } => {
            let _ = write!(out, "remove cut {}", name(id));
        }
        E::UpsertOpticalOp(op) => {
            out.push_str("optical_op ");
            print_output_op_fields(&mut out, op);
        }
        E::RemoveOpticalOp { id } => {
            let _ = write!(out, "remove optical_op {}", name(id));
        }
        E::SetOpticalOpEnabled { id, enabled } => {
            let _ = write!(out, "toggle optical_op {} enabled={enabled}", name(id));
        }
        E::UpsertAudioOp(op) => {
            out.push_str("audio_op ");
            print_output_op_fields(&mut out, op);
        }
        E::RemoveAudioOp { id } => {
            let _ = write!(out, "remove audio_op {}", name(id));
        }
        E::SetAudioOpEnabled { id, enabled } => {
            let _ = write!(out, "toggle audio_op {} enabled={enabled}", name(id));
        }
        E::UpsertOverlay(ov) => {
            out.push_str("overlay ");
            print_overlay_fields(&mut out, ov);
        }
        E::RemoveOverlay { id } => {
            let _ = write!(out, "remove overlay {}", name(id));
        }
    }
    out
}

/// Parse an `output <cut|optical_op|audio_op|overlay|remove|toggle> ...` script line into an [`gauge_model::OutputEdit`].
pub(crate) fn read_output_command(mut f: Fields<'_>) -> Step<gauge_model::OutputEdit> {
    use gauge_model::OutputEdit as E;
    let line = f.line();
    let sub = f.word(1, "output subcommand")?;
    match sub {
        "cut" => {
            let id = f.word(2, "a cut id")?.to_owned();
            Ok(E::UpsertCut(read_cut_fields(id, f, 3)?))
        }
        "optical_op" => {
            let id = f.word(2, "an optical_op id")?.to_owned();
            Ok(E::UpsertOpticalOp(read_output_op_fields(
                id,
                "optical_op",
                f,
                3,
            )?))
        }
        "audio_op" => {
            let id = f.word(2, "an audio_op id")?.to_owned();
            Ok(E::UpsertAudioOp(read_output_op_fields(
                id, "audio_op", f, 3,
            )?))
        }
        "overlay" => {
            let id = f.word(2, "an overlay id")?.to_owned();
            Ok(E::UpsertOverlay(read_overlay_fields(id, f, 3)?))
        }
        "remove" => {
            let kind = f.word(2, "cut, optical_op, audio_op, or overlay")?;
            let id = f.word(3, "an output entry id")?.to_owned();
            f.finish(4)?;
            match kind {
                "cut" => Ok(E::RemoveCut { id }),
                "optical_op" => Ok(E::RemoveOpticalOp { id }),
                "audio_op" => Ok(E::RemoveAudioOp { id }),
                "overlay" => Ok(E::RemoveOverlay { id }),
                other => Err(line.error(1, format!("cannot remove output entry `{other}`"))),
            }
        }
        "toggle" => {
            let kind = f.word(2, "optical_op or audio_op")?;
            let id = f.word(3, "an op id")?.to_owned();
            let enabled = f.take_text("enabled")?.is_none_or(|s| s != "false");
            f.finish(4)?;
            match kind {
                "optical_op" => Ok(E::SetOpticalOpEnabled { id, enabled }),
                "audio_op" => Ok(E::SetAudioOpEnabled { id, enabled }),
                other => Err(line.error(1, format!("cannot toggle output entry `{other}`"))),
            }
        }
        other => Err(line.error(1, format!("unknown output command `{other}`"))),
    }
}

fn read_cut_fields(id: String, mut f: Fields<'_>, finish_at: usize) -> Step<ObserverCut> {
    let line = f.line();
    let parse_i64 = |text: &str| {
        text.parse::<i64>()
            .map_err(|_| format!("`{text}` is not an integer"))
    };
    let parse_i32 = |text: &str| {
        text.parse::<i32>()
            .map_err(|_| format!("`{text}` is not an integer"))
    };
    let observer_id = f
        .take_text("observer")?
        .ok_or_else(|| line.error(1, "cut requires `observer=`"))?
        .to_owned();
    let layer = f.take_with("layer", parse_i32)?.unwrap_or(0);
    let out_start_flicks = f.take_with("out", parse_i64)?.unwrap_or(0);
    let duration_flicks = f
        .take_with("dur", parse_i64)?
        .ok_or_else(|| line.error(1, "cut requires `dur=`"))?;
    let world_start_flicks = f.take_with("world", parse_i64)?.unwrap_or(0);
    let time_scale = f.take_with("scale", read_number)?.unwrap_or(1.0);
    let audio_observer_id = f.take_text("audio_observer")?.map(str::to_owned);
    let audio_offset_flicks = f.take_with("audio_offset", parse_i64)?.unwrap_or(0);
    let transition = f.take_text("transition")?.map(str::to_owned);
    let transition_flicks = f.take_with("trans_dur", parse_i64)?.unwrap_or(0);
    let transition_code = f.take_text("trans_code")?.map(str::to_owned);
    let transition_aux = f.take_text("trans_aux")?.map(str::to_owned);
    let transition_align = match f.take_text("trans_align")? {
        Some(s) => gauge_model::Align::parse(s)
            .ok_or_else(|| line.error(1, format!("unknown trans_align `{s}`")))?,
        None => gauge_model::Align::Center,
    };
    let audio_crossfade = f.take_text("audio_crossfade")?.map(str::to_owned);
    let rect_norm = f
        .take_with("rect", places::<4>)?
        .unwrap_or([0.0, 0.0, 1.0, 1.0]);
    let blend = f.take_text("blend")?.map(str::to_owned);
    let opacity = f.take_with("opacity", read_number)?.unwrap_or(1.0);
    f.finish(finish_at)?;
    Ok(ObserverCut {
        id,
        observer_id,
        layer,
        out_start_flicks,
        duration_flicks,
        world_start_flicks,
        time_scale,
        audio_observer_id,
        audio_offset_flicks,
        transition,
        transition_flicks,
        transition_code,
        transition_aux,
        transition_align,
        audio_crossfade,
        rect_norm,
        blend,
        opacity,
        ..Default::default()
    })
}

fn read_output_op_fields(
    id: String,
    word: &str,
    mut f: Fields<'_>,
    finish_at: usize,
) -> Step<OutputKernelOp> {
    let line = f.line();
    let parse_i64 = |text: &str| {
        text.parse::<i64>()
            .map_err(|_| format!("`{text}` is not an integer"))
    };
    let kind = f
        .take_text("kind")?
        .ok_or_else(|| line.error(1, format!("{word} requires `kind=`")))?
        .to_owned();
    let op = f.take_text("op")?.map(str::to_owned);
    let code = f.take_text("code")?.map(str::to_owned);
    let aux = f.take_text("aux")?.map(str::to_owned);
    let asset_path = f.take_text("asset")?.map(str::to_owned);
    let start_flicks = f.take_with("start", parse_i64)?;
    let duration_flicks = f.take_with("dur", parse_i64)?;
    let blend = f.take_text("blend")?.map(str::to_owned);
    let opacity = f.take_with("opacity", read_number)?.unwrap_or(1.0);
    let mix = f.take_with("mix", read_number)?.unwrap_or(1.0);
    let enabled = f.take_text("enabled")?.is_none_or(|s| s != "false");
    let params: BTreeMap<String, f64> = match f.take_text("params")? {
        Some(raw) => serde_json::from_str(raw)
            .map_err(|e| line.error(1, format!("invalid output params JSON: {e}")))?,
        None => BTreeMap::new(),
    };
    f.finish(finish_at)?;
    Ok(OutputKernelOp {
        id,
        kind,
        op,
        code,
        params,
        aux,
        asset_path,
        start_flicks,
        duration_flicks,
        blend,
        opacity,
        mix,
        enabled,
        ..Default::default()
    })
}

fn read_overlay_fields(id: String, mut f: Fields<'_>, finish_at: usize) -> Step<OutputOverlay> {
    let line = f.line();
    let parse_i64 = |text: &str| {
        text.parse::<i64>()
            .map_err(|_| format!("`{text}` is not an integer"))
    };
    let parse_i32 = |text: &str| {
        text.parse::<i32>()
            .map_err(|_| format!("`{text}` is not an integer"))
    };
    let ks = f.take_text("kind")?.unwrap_or("title");
    let kind = OverlayKind::from_id(ks)
        .ok_or_else(|| line.error(1, format!("unknown overlay kind `{ks}`")))?;
    let stage = match f.take_text("stage")? {
        Some(s) => gauge_model::OverlayStage::from_id(s)
            .ok_or_else(|| line.error(1, format!("unknown overlay stage `{s}`")))?,
        None => gauge_model::OverlayStage::PostGrade,
    };
    let z_order = f.take_with("z", parse_i32)?.unwrap_or(0);
    let start_flicks = f.take_with("start", parse_i64)?.unwrap_or(0);
    let duration_flicks = f
        .take_with("dur", parse_i64)?
        .ok_or_else(|| line.error(1, "overlay requires `dur=`"))?;
    let rect_norm = f
        .take_with("rect", places::<4>)?
        .unwrap_or([0.0, 0.0, 1.0, 1.0]);
    let opacity = f.take_with("opacity", read_number)?.unwrap_or(1.0);
    let blend = f.take_text("blend")?.map(str::to_owned);
    let enabled = f.take_text("enabled")?.is_none_or(|s| s != "false");
    let text = f.take_text("text")?.map(str::to_owned);
    let asset_path = f.take_text("asset")?.map(str::to_owned);
    let style: BTreeMap<String, String> = match f.take_text("style")? {
        Some(raw) => serde_json::from_str(raw)
            .map_err(|e| line.error(1, format!("invalid overlay style JSON: {e}")))?,
        None => BTreeMap::new(),
    };
    f.finish(finish_at)?;
    Ok(OutputOverlay {
        id,
        kind,
        stage,
        z_order,
        start_flicks,
        duration_flicks,
        text,
        asset_path,
        rect_norm,
        opacity,
        blend,
        style,
        enabled,
        ..Default::default()
    })
}

fn read_output_entry(output: &mut OutputGraph, word: &str, f: Fields<'_>) -> Step {
    let line = f.line();
    let id = f.word(1, "an output entry id")?.to_owned();
    match word {
        "cut" => output.cuts.push(read_cut_fields(id, f, 2)?),
        "optical_op" => output
            .optical_ops
            .push(read_output_op_fields(id, "optical_op", f, 2)?),
        "audio_op" => output
            .audio_ops
            .push(read_output_op_fields(id, "audio_op", f, 2)?),
        "overlay" => output.overlays.push(read_overlay_fields(id, f, 2)?),
        "annotate" => output.annotations.push(physics::read_annotation(id, f, 2)?),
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

/// A world as JSON, for a program that reads a document's world through the engine (`world`
/// of a sequence in `gauge check --view`): `frame`, `clock_strata`, `fps`, `seconds`,
/// `base_camera`, `auto_lights`, `light_order`, `object_order`, `objects`, `physics`, and
/// `output`, each where the world says it.
pub fn world_json(world: &World) -> serde_json::Value {
    use serde_json::{json, Value as Json};
    let mut out = obj(json!({ "frame": world.frame.id() }));
    if let Some(s) = world.clock_strata.as_deref() {
        let mut m = obj(
            json!({ "optical_hz": s.optical_hz, "macro_hz": s.macro_hz, "acoustic_hz": s.acoustic_hz }),
        );
        put_opt(&mut m, "micro_hz", s.micro_hz);
        out.insert("clock_strata".into(), Json::Object(m));
    }
    put_opt(&mut out, "fps", world.fps);
    put_opt(&mut out, "seconds", world.seconds);
    if !world.base_camera.is_empty() {
        out.insert(
            "base_camera".into(),
            world.base_camera.iter().map(|k| json!({"t":k.t,"x":k.x,"y":k.y,"z":k.z,"pan":k.pan,"tilt":k.tilt,"roll":k.roll,"fov":k.fov})).collect::<Vec<_>>().into(),
        );
    }
    if !world.auto_lights.is_empty() {
        out.insert(
            "auto_lights".into(),
            world.auto_lights.iter().map(|l| {
                let mut m = obj(json!({ "id": l.id.as_str() }));
                if let Some(s) = &l.said {
                    m.insert("said".into(), json!({"kind":s.kind,"pos":s.at,"color":s.color,"intensity":s.intensity,"shadow":s.shadow,"size":s.size,"image":s.image,"sh_coeffs":s.sh}));
                }
                Json::Object(m)
            }).collect::<Vec<_>>().into(),
        );
    }
    for (k, ids) in [
        ("light_order", &world.light_order),
        ("object_order", &world.object_order),
    ] {
        if !ids.is_empty() {
            out.insert(
                k.into(),
                ids.iter().map(Id::as_str).collect::<Vec<_>>().into(),
            );
        }
    }
    if !world.entities.is_empty() {
        out.insert(
            "objects".into(),
            world
                .entities
                .iter()
                .map(entity_json)
                .collect::<Vec<_>>()
                .into(),
        );
    }
    if let Some(p) = world.physics.as_deref() {
        out.insert("physics".into(), physics_json(p));
    }
    if let Some(o) = world.output.as_deref() {
        out.insert("output".into(), output_json(o));
    }
    Json::Object(out)
}

fn obj(v: serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
    match v {
        serde_json::Value::Object(m) => m,
        _ => serde_json::Map::new(),
    }
}

fn q_wxyz(pose: &gauge_model::world::physics::Se3) -> [f64; 4] {
    [pose.rot.w, pose.rot.x, pose.rot.y, pose.rot.z]
}

fn put_opt<T: Into<serde_json::Value>>(
    m: &mut serde_json::Map<String, serde_json::Value>,
    k: &str,
    v: Option<T>,
) {
    if let Some(v) = v {
        m.insert(k.into(), v.into());
    }
}

macro_rules! put_opt_val {
    ($m:expr, $k:expr, $v:expr) => {
        if let Some(v) = $v {
            $m.insert($k.into(), serde_json::json!(v));
        }
    };
}

fn put_if<T: Into<serde_json::Value>>(
    m: &mut serde_json::Map<String, serde_json::Value>,
    k: &str,
    cond: bool,
    v: T,
) {
    if cond {
        m.insert(k.into(), v.into());
    }
}

fn graph_json(graph: &gauge_model::world::physics::GeoGraphSpec) -> serde_json::Value {
    serde_json::to_value(graph).unwrap_or_else(|_| serde_json::json!({}))
}

fn physics_json(phys: &gauge_model::world::PhysicsSystem) -> serde_json::Value {
    use serde_json::{json, Value as Json};
    let ports: Vec<Json> = phys.ports.iter().map(|p| {
        let mut m = obj(json!({"id": p.id.as_str(), "a": p.endpoint_a.as_str(), "b": p.endpoint_b.as_str(), "kind": p.kind.id(), "z0": p.z0_impedance}));
        put_opt(&mut m, "substeps", p.multirate_substeps);
        Json::Object(m)
    }).collect();
    let sensors: Vec<Json> = phys.sensors.iter().map(|s| {
        let mut m = obj(json!({"id": s.id.as_str(), "kind": s.kind.id(), "pos": s.pose.trans, "q_wxyz": q_wxyz(&s.pose)}));
        put_opt(&mut m, "mount", s.mount_domain.as_deref());
        if let (Some(w), Some(h)) = (s.width, s.height) {
            m.insert("width".into(), w.into());
            m.insert("height".into(), h.into());
        }
        put_opt(&mut m, "fov", s.fov_y_deg);
        if let Some(t) = &s.toric {
            let mut tm = serde_json::Map::new();
            put_if(&mut tm, "look_at", !t.look_at.is_empty(), t.look_at.as_str());
            put_opt(&mut tm, "framing", t.framing.as_deref());
            put_opt(&mut tm, "headroom", t.headroom);
            put_opt(&mut tm, "frame_x", t.frame_x);
            put_opt(&mut tm, "avoid", t.avoid.as_deref());
            m.insert("toric".into(), Json::Object(tm));
        }
        Json::Object(m)
    }).collect();
    let emitters: Vec<Json> = phys.emitters.iter().map(|e| {
        let mut m = obj(json!({"id": e.id.as_str(), "kind": e.kind.id(), "pos": e.position, "vel": e.velocity, "intensity": e.intensity}));
        put_opt(&mut m, "radius", e.radius);
        put_opt(&mut m, "freq", e.freq_hz);
        Json::Object(m)
    }).collect();
    let annotations: Vec<Json> = phys.annotations.iter().map(|a| {
        let mut m = obj(json!({
            "id": a.id.as_str(), "domain": a.domain.as_str(), "port": a.port.as_str(),
            "t_flicks": a.t_flicks, "interpolation": a.interpolation.id(), "origin": a.origin.id(),
            "value": serde_json::from_str::<Json>(&a.value.to_json()).unwrap_or_else(|_| json!({})),
        }));
        put_opt(&mut m, "duration_flicks", a.duration_flicks);
        if !a.tags.is_empty() {
            m.insert("tags".into(), json!(a.tags));
        }
        Json::Object(m)
    }).collect();
    let mut out = obj(json!({
        "gravity": phys.gravity, "ground_y": phys.ground_y, "substeps": phys.substeps,
        "domains": phys.domains.iter().map(physics_domain_json).collect::<Vec<_>>(),
        "ports": ports, "sensors": sensors, "emitters": emitters, "annotations": annotations,
    }));
    if !phys.lights.is_empty() {
        out.insert("lights".into(), phys.lights.iter().map(|l| {
            let mut m = obj(json!({
                "id": l.id.as_str(), "kind": l.kind.id(), "pos": l.pose.trans,
                "q_wxyz": q_wxyz(&l.pose), "color_rgb": l.color_rgb, "intensity": l.intensity, "shadow": l.shadow,
            }));
            put_opt(&mut m, "radius_m", l.radius_m);
            put_opt(&mut m, "spot_cone_deg", l.spot_cone_deg);
            put_opt(&mut m, "shadow_strength", l.shadow_strength);
            put_opt(&mut m, "environment_path", l.environment_path.as_deref());
            put_opt_val!(&mut m, "sh_coeffs", l.sh_coeffs.as_ref().map(|sh| sh.as_slice()));
            Json::Object(m)
        }).collect::<Vec<_>>().into());
    }
    if !phys.media_sources.is_empty() {
        out.insert("media_sources".into(), phys.media_sources.iter().map(|ms| {
            let mut m = obj(json!({
                "id": ms.id.as_str(), "kind": ms.kind.id(), "media_path": ms.media_path.as_str(),
                "pos": ms.pose.trans, "q_wxyz": q_wxyz(&ms.pose), "size_m": ms.size_m,
                "start_flicks": ms.start_flicks, "rate_scale": ms.rate_scale, "gain_db": ms.gain_db,
            }));
            put_if(&mut m, "source_in_flicks", ms.source_in_flicks != 0, ms.source_in_flicks);
            put_opt(&mut m, "duration_flicks", ms.duration_flicks);
            put_if(&mut m, "loop_media", ms.loop_media, true);
            put_if(&mut m, "enabled", !ms.enabled, false);
            Json::Object(m)
        }).collect::<Vec<_>>().into());
    }
    Json::Object(out)
}

fn output_json(output: &OutputGraph) -> serde_json::Value {
    use serde_json::{json, Value as Json};
    let op_json = |op: &OutputKernelOp| -> Json {
        let mut m =
            obj(json!({"id": op.id.as_str(), "kind": op.kind.as_str(), "enabled": op.enabled}));
        put_opt(&mut m, "op", op.op.as_deref());
        put_opt(&mut m, "code", op.code.as_deref());
        put_opt(&mut m, "aux", op.aux.as_deref());
        put_if(
            &mut m,
            "opacity",
            (op.opacity - 1.0).abs() > 0.0,
            op.opacity,
        );
        put_if(&mut m, "mix", (op.mix - 1.0).abs() > 0.0, op.mix);
        put_opt(&mut m, "blend", op.blend.as_deref());
        put_opt(&mut m, "start_flicks", op.start_flicks);
        put_opt(&mut m, "duration_flicks", op.duration_flicks);
        put_opt(&mut m, "asset_path", op.asset_path.as_deref());
        if !op.params.is_empty() {
            m.insert("params".into(), json!(op.params));
        }
        Json::Object(m)
    };
    let cuts: Vec<Json> = output
        .cuts
        .iter()
        .map(|c| {
            let mut m = obj(json!({
                "id": c.id.as_str(), "observer_id": c.observer_id.as_str(),
                "out_start_flicks": c.out_start_flicks, "duration_flicks": c.duration_flicks,
                "world_start_flicks": c.world_start_flicks, "time_scale": c.time_scale,
            }));
            put_if(&mut m, "layer", c.layer != 0, c.layer);
            put_opt(&mut m, "audio_observer_id", c.audio_observer_id.as_deref());
            put_if(
                &mut m,
                "audio_offset_flicks",
                c.audio_offset_flicks != 0,
                c.audio_offset_flicks,
            );
            put_opt(&mut m, "transition", c.transition.as_deref());
            put_if(
                &mut m,
                "transition_flicks",
                c.transition_flicks != 0,
                c.transition_flicks,
            );
            put_opt(&mut m, "transition_code", c.transition_code.as_deref());
            put_opt(&mut m, "audio_crossfade", c.audio_crossfade.as_deref());
            if !c.optical_ops.is_empty() {
                m.insert(
                    "optical_ops".into(),
                    c.optical_ops.iter().map(op_json).collect::<Vec<_>>().into(),
                );
            }
            if !c.audio_ops.is_empty() {
                m.insert(
                    "audio_ops".into(),
                    c.audio_ops.iter().map(op_json).collect::<Vec<_>>().into(),
                );
            }
            if c.rect_norm != [0.0, 0.0, 1.0, 1.0] {
                m.insert("rect_norm".into(), json!(c.rect_norm));
            }
            put_opt(&mut m, "blend", c.blend.as_deref());
            put_if(&mut m, "opacity", (c.opacity - 1.0).abs() > 0.0, c.opacity);
            Json::Object(m)
        })
        .collect();
    let overlays: Vec<Json> = output
        .overlays
        .iter()
        .map(|ov| {
            let mut m = obj(json!({
                "id": ov.id.as_str(), "kind": ov.kind.id(), "stage": ov.stage.id(),
                "start_flicks": ov.start_flicks, "duration_flicks": ov.duration_flicks,
                "rect_norm": ov.rect_norm, "opacity": ov.opacity,
            }));
            put_if(&mut m, "z_order", ov.z_order != 0, ov.z_order);
            put_opt(&mut m, "blend", ov.blend.as_deref());
            put_if(&mut m, "enabled", !ov.enabled, false);
            put_opt(&mut m, "text", ov.text.as_deref());
            put_opt(&mut m, "asset_path", ov.asset_path.as_deref());
            if !ov.style.is_empty() {
                m.insert("style".into(), json!(ov.style));
            }
            if !ov.effects.is_empty() {
                m.insert(
                    "effects".into(),
                    ov.effects.iter().map(op_json).collect::<Vec<_>>().into(),
                );
            }
            Json::Object(m)
        })
        .collect();
    json!({
        "cuts": cuts,
        "optical_ops": output.optical_ops.iter().map(op_json).collect::<Vec<_>>(),
        "audio_ops": output.audio_ops.iter().map(op_json).collect::<Vec<_>>(),
        "overlays": overlays,
    })
}

fn physics_domain_json(domain: &gauge_model::world::PhysicsDomainSpec) -> serde_json::Value {
    use gauge_model::world::{
        FluidAdvectionDecl, FluidTurbulenceDecl, MpmIntegratorDecl, PhysicsDomainSpec as D,
    };
    use serde_json::{json, Value as Json};
    match domain {
        D::RigidBody {
            id,
            pose,
            linear_vel,
            angular_vel,
            mass,
            restitution,
            friction,
            collider,
            color,
            is_static,
        } => json!({
            "kind": "body", "id": id.as_str(), "pos": pose.trans, "q_wxyz": q_wxyz(pose),
            "vel": linear_vel, "omega": angular_vel, "mass": mass, "restitution": restitution,
            "friction": friction, "shape": collider.format_spec(), "color": color, "is_static": is_static,
        }),
        D::Fracture {
            id,
            graph,
            density,
            glue_strength,
            restitution,
            friction,
        } => json!({
            "kind": "fracture", "id": id.as_str(), "density": density, "glue": glue_strength,
            "restitution": restitution, "friction": friction, "graph": graph_json(graph),
        }),
        D::Cloth {
            id,
            graph,
            stretch_stiffness,
            bending_stiffness,
            damping,
            use_ipc,
            pinned_vertices,
            area_density,
            contact_margin,
            self_collision,
        } => {
            let mut m = obj(json!({
                "kind": "cloth", "id": id.as_str(), "stretch": stretch_stiffness,
                "bend": bending_stiffness, "damping": damping, "ipc": use_ipc,
                "pins": pinned_vertices, "graph": graph_json(graph),
            }));
            put_opt(&mut m, "area_density", *area_density);
            put_opt(&mut m, "contact_margin", *contact_margin);
            put_if(&mut m, "self_collision", *self_collision, true);
            Json::Object(m)
        }
        D::TetFem {
            id,
            graph,
            youngs_modulus,
            poisson_ratio,
            density,
            damping,
            pinned_vertices,
        } => {
            let mut m = obj(json!({
                "kind": "tet_fem", "id": id.as_str(), "youngs": youngs_modulus,
                "poisson": poisson_ratio, "density": density, "graph": graph_json(graph),
            }));
            put_opt(&mut m, "damping", *damping);
            if !pinned_vertices.is_empty() {
                m.insert("pins".into(), json!(pinned_vertices));
            }
            Json::Object(m)
        }
        D::Mpm {
            id,
            graph,
            material,
            dims,
            voxel_size,
            origin,
            density,
            field_wrangle,
            particle_spacing,
            initial_velocity,
            integrator,
            flip_ratio,
            boundary_friction,
            cfl,
        } => {
            let mut m = obj(json!({
                "kind": "mpm", "id": id.as_str(), "material": material.format_spec(), "dims": dims,
                "voxel": voxel_size, "origin": origin, "density": density, "graph": graph_json(graph),
            }));
            put_opt(&mut m, "particle_spacing", *particle_spacing);
            if *initial_velocity != [0.0; 3] {
                m.insert("initial_velocity".into(), json!(initial_velocity));
            }
            put_if(
                &mut m,
                "integrator",
                *integrator != MpmIntegratorDecl::ExplicitApic,
                integrator.format_spec(),
            );
            put_if(&mut m, "flip_ratio", *flip_ratio != 0.0, *flip_ratio);
            put_opt(&mut m, "boundary_friction", *boundary_friction);
            put_opt(&mut m, "cfl", *cfl);
            put_opt(&mut m, "wrangle", field_wrangle.as_deref());
            Json::Object(m)
        }
        D::Fluid {
            id,
            dims,
            voxel_size,
            origin,
            buoyancy_beta,
            vorticity_confinement,
            field_wrangle,
            advection,
            turbulence,
            open_top,
            use_mgpcg,
            density_dissipation,
            temperature_cooling,
            multiphase,
        } => {
            let mut m = obj(json!({
                "kind": "fluid", "id": id.as_str(), "dims": dims, "voxel": voxel_size,
                "origin": origin, "buoyancy": buoyancy_beta, "vorticity": vorticity_confinement,
            }));
            put_if(
                &mut m,
                "advection",
                *advection != FluidAdvectionDecl::MacCormack,
                advection.format_spec(),
            );
            put_if(
                &mut m,
                "turbulence",
                *turbulence != FluidTurbulenceDecl::LegacyVorticity,
                turbulence.format_spec(),
            );
            put_if(&mut m, "open_top", !*open_top, false);
            put_if(&mut m, "use_mgpcg", !*use_mgpcg, false);
            put_opt(&mut m, "density_dissipation", *density_dissipation);
            put_opt(&mut m, "temperature_cooling", *temperature_cooling);
            if let Some(mp) = multiphase {
                m.insert("multiphase".into(), mp.format_spec().into());
            }
            put_opt(&mut m, "wrangle", field_wrangle.as_deref());
            Json::Object(m)
        }
        D::Articulation {
            id,
            urdf_xml,
            base_pose,
            initial_q,
            use_hydroelastic,
            enable_self_collision,
            hydroelastic_modulus,
        } => {
            let mut m = obj(json!({
                "kind": "articulation", "id": id.as_str(), "pos": base_pose.trans,
                "q_wxyz": q_wxyz(base_pose), "q0": initial_q,
            }));
            put_if(&mut m, "use_hydroelastic", *use_hydroelastic, true);
            put_if(
                &mut m,
                "enable_self_collision",
                *enable_self_collision,
                true,
            );
            put_opt(&mut m, "hydroelastic_modulus", *hydroelastic_modulus);
            put_opt(&mut m, "urdf", urdf_xml.as_deref());
            Json::Object(m)
        }
        D::CosseratRod {
            id,
            points,
            radius,
            density,
            stretch_compliance,
            bend_compliance,
            twist_compliance,
            pinned_nodes,
        } => {
            let mut m = obj(json!({
                "kind": "rod", "id": id.as_str(), "points": points, "radius": radius,
                "density": density, "stretch": stretch_compliance, "bend": bend_compliance, "twist": twist_compliance,
            }));
            if !pinned_nodes.is_empty() {
                m.insert("pins".into(), json!(pinned_nodes));
            }
            Json::Object(m)
        }
        D::AcousticCavity {
            id,
            dims,
            voxel_size,
            origin,
            speed_of_sound,
            air_density,
            absorption,
            material,
        } => {
            let mut m = obj(json!({
                "kind": "cavity", "id": id.as_str(), "dims": dims, "voxel": voxel_size,
                "origin": origin, "c": speed_of_sound, "rho": air_density,
            }));
            put_opt(&mut m, "absorption", *absorption);
            put_opt(&mut m, "material", material.as_deref());
            Json::Object(m)
        }
        D::ChipCochainField {
            id,
            axiom_mask,
            dims,
            voxel_size,
            origin,
        } => json!({
            "kind": "chip", "id": id.as_str(), "mask": axiom_mask, "dims": dims, "voxel": voxel_size, "origin": origin,
        }),
        D::AcousticBody {
            id,
            pose,
            graph_json: raw,
            material,
        } => json!({
            "kind": "acoustic_body", "id": id.as_str(), "pos": pose.trans, "q_wxyz": q_wxyz(pose),
            "material": material.as_str(), "graph": serde_json::from_str::<Json>(raw).unwrap_or_else(|_| Json::String(raw.clone())),
        }),
        D::AnalogCircuit {
            id,
            pose,
            graph_json: raw,
        } => json!({
            "kind": "circuit", "id": id.as_str(), "pos": pose.trans, "q_wxyz": q_wxyz(pose),
            "graph": serde_json::from_str::<Json>(raw).unwrap_or_else(|_| Json::String(raw.clone())),
        }),
        D::VisualMesh {
            id,
            asset_path,
            geo_graph,
            pose,
            scale,
            is_environment_shell,
            material_override,
            props,
        } => {
            let mut m = obj(json!({
                "kind": "visual_mesh", "id": id.as_str(), "pos": pose.trans, "q_wxyz": q_wxyz(pose),
                "scale": scale, "is_environment_shell": is_environment_shell,
            }));
            put_opt(&mut m, "asset_path", asset_path.as_deref());
            put_opt(&mut m, "material_override", material_override.as_deref());
            if let Some(g) = geo_graph {
                m.insert("graph".into(), graph_json(g));
            }
            if let Some(p) = props.as_deref() {
                put_opt(&mut m, "parent", p.parent.as_deref());
                put_opt_val!(&mut m, "fit_height", p.fit_height);
                put_opt(&mut m, "unlit", p.unlit);
                put_opt_val!(&mut m, "color_rgb", p.color_rgb);
                put_opt_val!(&mut m, "roughness", p.roughness);
                put_opt_val!(&mut m, "metallic", p.metallic);
                put_opt_val!(&mut m, "emissive", p.emissive);
                put_opt_val!(&mut m, "opacity", p.opacity);
                put_opt(&mut m, "role", p.role.as_deref());
                put_opt(&mut m, "enabled", p.enabled);
                put_opt(&mut m, "handles", p.handles.as_deref());
                put_opt(&mut m, "surface_shader", p.surface_shader.as_deref());
                put_opt(&mut m, "filmed", p.filmed);
                put_opt(&mut m, "prompt", p.prompt.as_deref());
            }
            Json::Object(m)
        }
        D::VisualText {
            id,
            text,
            pose,
            scale,
            parent,
            font,
            size_m,
            color_rgb,
            opacity,
            enabled,
        } => {
            let mut m = obj(json!({
                "kind": "visual_text", "id": id.as_str(), "text": text.as_str(),
                "pos": pose.trans, "q_wxyz": q_wxyz(pose), "scale": scale,
                "size_m": size_m, "color_rgb": color_rgb, "opacity": opacity, "enabled": enabled,
            }));
            put_opt(&mut m, "parent", parent.as_deref());
            put_opt(&mut m, "font", font.as_deref());
            Json::Object(m)
        }
    }
}

fn entity_json(entity: &Entity) -> serde_json::Value {
    use serde_json::{json, Value as Json};
    let mut out = obj(json!({ "id": entity.id.as_str() }));
    put_opt_val!(&mut out, "retime", entity.retime);
    if let Some(parent) = &entity.parent {
        out.insert(
            "parent".into(),
            parent.as_ref().map_or(Json::Null, |p| p.as_str().into()),
        );
    }
    for (k, place) in [
        ("mid", entity.mid),
        ("min", entity.min),
        ("max", entity.max),
    ] {
        put_opt_val!(&mut out, k, place);
    }
    if !entity.base.is_empty() {
        out.insert(
            "base".into(),
            entity
                .base
                .iter()
                .map(|k| {
                    let mut p = obj(json!({"t": k.t, "at": k.at}));
                    put_opt_val!(&mut p, "turn", k.turn);
                    put_opt_val!(&mut p, "q", k.q);
                    Json::Object(p)
                })
                .collect::<Vec<_>>()
                .into(),
        );
    }
    for (k, values) in [("has", &entity.has), ("said", &entity.said)] {
        if !values.is_empty() {
            out.insert(
                k.into(),
                Json::Object(
                    values
                        .iter()
                        .map(|(n, v)| {
                            (
                                n.clone(),
                                match v {
                                    Said::None => Json::Null,
                                    Said::Bool(b) => (*b).into(),
                                    Said::Number(x) => (*x).into(),
                                    Said::Text(t) => t.as_str().into(),
                                },
                            )
                        })
                        .collect(),
                ),
            );
        }
    }
    Json::Object(out)
}

#[cfg(test)]
mod json_tests {
    use super::*;
    use gauge_model::world::physics::{GeoGraphSpec, Quat, Se3};
    use gauge_model::world::{
        AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ColliderDecl,
        ControlAnnotation, DiracCouplingKind, DiracPortDecl, EmitterDecl, EmitterKind,
        FluidAdvectionDecl, FluidTurbulenceDecl, MpmIntegratorDecl, MpmMaterialDecl,
        MultirateClockStrata, PhysicsDomainSpec, PhysicsSystem, SensorDecl, SensorKind,
    };

    #[test]
    fn world_json_emits_frame_clock_strata_and_full_wave1_physics() {
        let mut world = World::metric_y_up();
        world.clock_strata = Some(Box::new(MultirateClockStrata {
            optical_hz: 60,
            macro_hz: 240,
            acoustic_hz: 48_000,
            micro_hz: Some(960_000),
        }));
        world.fps = Some(60.0);
        world.seconds = Some(2.0);
        let box_graph = GeoGraphSpec {
            nodes: Vec::new(),
            output: "out".into(),
        };
        let mut ann_tags = BTreeMap::new();
        ann_tags.insert("phrase".into(), "A".into());
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            substeps: 6,
            domains: vec![
                PhysicsDomainSpec::RigidBody {
                    id: "hero".into(),
                    pose: Se3::new(Quat::IDENTITY, [0.0, 1.0, 0.0]),
                    linear_vel: [0.5, 0.0, 0.0],
                    angular_vel: [0.0, 1.2, 0.0],
                    mass: 2.0,
                    restitution: 0.3,
                    friction: 0.6,
                    collider: ColliderDecl::Capsule {
                        radius: 0.1,
                        length: 0.5,
                    },
                    color: [0.75, 0.35, 0.22],
                    is_static: false,
                },
                PhysicsDomainSpec::Cloth {
                    id: "cape".into(),
                    graph: box_graph.clone(),
                    stretch_stiffness: 12.0,
                    bending_stiffness: 0.2,
                    damping: 0.03,
                    use_ipc: true,
                    pinned_vertices: vec![0, 1],
                    area_density: Some(0.4),
                    contact_margin: Some(0.02),
                    self_collision: true,
                },
                PhysicsDomainSpec::TetFem {
                    id: "gel".into(),
                    graph: box_graph.clone(),
                    youngs_modulus: 6000.0,
                    poisson_ratio: 0.35,
                    density: 1100.0,
                    damping: Some(0.05),
                    pinned_vertices: vec![0],
                },
                PhysicsDomainSpec::Mpm {
                    id: "snow".into(),
                    graph: box_graph.clone(),
                    material: MpmMaterialDecl::NeoHookean {
                        youngs_modulus: 4000.0,
                        poisson_ratio: 0.25,
                    },
                    dims: [8, 8, 8],
                    voxel_size: 0.1,
                    origin: [-0.4, 0.0, -0.4],
                    density: 900.0,
                    field_wrangle: Some("v.y -= 1.0".into()),
                    particle_spacing: Some(0.05),
                    initial_velocity: [0.1, 0.0, 0.0],
                    integrator: MpmIntegratorDecl::ImplicitCg {
                        max_cg_iters: 24,
                        tol: 1e-5,
                    },
                    flip_ratio: 0.25,
                    boundary_friction: Some(0.4),
                    cfl: Some(0.35),
                },
                PhysicsDomainSpec::Fluid {
                    id: "smoke".into(),
                    dims: [12, 12, 12],
                    voxel_size: 0.1,
                    origin: [-0.6, 0.0, -0.6],
                    buoyancy_beta: 1.8,
                    vorticity_confinement: 0.35,
                    field_wrangle: Some("d *= 0.99".into()),
                    advection: FluidAdvectionDecl::CovectorFlowMap { reinit_interval: 6 },
                    turbulence: FluidTurbulenceDecl::WavePacketSgs {
                        strength: 0.2,
                        viscosity: 1e-4,
                        energy_budget_eta: 0.1,
                    },
                    open_top: false,
                    use_mgpcg: false,
                    density_dissipation: Some(0.01),
                    temperature_cooling: Some(0.02),
                    multiphase: Some(gauge_model::world::FluidMultiphaseDecl::default()),
                },
                PhysicsDomainSpec::Articulation {
                    id: "arm".into(),
                    urdf_xml: Some("<robot/>".into()),
                    base_pose: Se3::from_translation([0.0, 0.5, 0.0]),
                    initial_q: vec![0.25],
                    use_hydroelastic: true,
                    enable_self_collision: true,
                    hydroelastic_modulus: Some(1e5),
                },
                PhysicsDomainSpec::CosseratRod {
                    id: "wire".into(),
                    points: vec![[0.0, 1.0, 0.0], [0.2, 0.9, 0.0], [0.4, 1.0, 0.0]],
                    radius: 0.01,
                    density: 1200.0,
                    stretch_compliance: 1e-4,
                    bend_compliance: 1e-3,
                    twist_compliance: 1e-3,
                    pinned_nodes: vec![0, 2],
                },
                PhysicsDomainSpec::AcousticCavity {
                    id: "room".into(),
                    dims: [8, 8, 8],
                    voxel_size: 0.25,
                    origin: [-1.0, 0.0, -1.0],
                    speed_of_sound: 343.0,
                    air_density: 1.225,
                    absorption: Some(0.99),
                    material: Some("anechoic".into()),
                },
                PhysicsDomainSpec::ChipCochainField {
                    id: "die".into(),
                    axiom_mask: 0x46,
                    dims: [8, 8, 2],
                    voxel_size: 1e-4,
                    origin: [0.0; 3],
                },
                PhysicsDomainSpec::AcousticBody {
                    id: "cello".into(),
                    pose: Se3::from_translation([0.5, 0.8, 0.0]),
                    graph_json: "{\"num_nodes\":2}".into(),
                    material: "wood".into(),
                },
                PhysicsDomainSpec::AnalogCircuit {
                    id: "ladder".into(),
                    pose: Se3::from_translation([-0.5, 0.4, 0.0]),
                    graph_json: "{\"num_nodes\":3}".into(),
                },
            ],
            ports: vec![DiracPortDecl {
                id: "p0".into(),
                endpoint_a: "hero".into(),
                endpoint_b: "room".into(),
                kind: DiracCouplingKind::VibroAcoustic,
                z0_impedance: 415.0,
                multirate_substeps: Some(200),
            }],
            sensors: vec![SensorDecl {
                id: "cam0".into(),
                kind: SensorKind::Camera,
                pose: Se3::from_translation([0.0, 0.8, 2.0]),
                mount_domain: Some("arm".into()),
                width: Some(320),
                height: Some(180),
                fov_y_deg: Some(45.0),
                toric: None,
            }],
            emitters: vec![EmitterDecl {
                id: "hum".into(),
                kind: EmitterKind::AcousticSource,
                position: [0.2, 0.5, 0.0],
                velocity: [0.0; 3],
                intensity: 0.8,
                radius: Some(0.1),
                freq_hz: Some(220.0),
            }],
            lights: Vec::new(),
            media_sources: Vec::new(),
            annotations: vec![ControlAnnotation {
                id: "bow0".into(),
                domain: "cello".into(),
                port: "bow_contact".into(),
                t_flicks: 0,
                duration_flicks: Some(705_600_000),
                value: AnnotationValue::Curve(vec![
                    (0, vec![0.4, 0.8]),
                    (705_600_000, vec![0.2, 0.5]),
                ]),
                interpolation: AnnotationInterpolation::Pchip,
                origin: AnnotationOrigin::UserControl,
                tags: ann_tags,
            }],
        }));
        let v = world_json(&world);
        assert_eq!(v["frame"], "metric_y_up");
        assert_eq!(v["clock_strata"]["optical_hz"], 60);
        assert_eq!(v["clock_strata"]["micro_hz"], 960_000);
        assert_eq!(v["physics"]["substeps"], 6);
        assert_eq!(v["physics"]["ground_y"], 0.0);
        let domains = v["physics"]["domains"].as_array().expect("domains array");
        assert_eq!(domains.len(), 11);
        assert_eq!(domains[0]["kind"], "body");
        assert_eq!(domains[0]["shape"], "capsule:0.1,0.5");
        assert_eq!(domains[1]["area_density"], 0.4);
        assert_eq!(domains[1]["self_collision"], true);
        assert_eq!(domains[3]["integrator"], "implicit_cg:24,0.00001");
        assert_eq!(domains[4]["advection"], "covector_flow_map:6");
        assert_eq!(domains[9]["kind"], "acoustic_body");
        assert_eq!(domains[10]["kind"], "circuit");
        assert_eq!(v["physics"]["ports"][0]["substeps"], 200);
        assert_eq!(v["physics"]["sensors"][0]["width"], 320);
        assert_eq!(v["physics"]["annotations"][0]["value"]["kind"], "curve");
        let default_w = world_json(&World::default());
        assert_eq!(default_w["frame"], "metric_y_up");
        assert!(default_w.get("physics").is_none());
    }
}
