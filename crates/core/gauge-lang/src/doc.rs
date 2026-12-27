//! The `.gauge` document: the canonical, human- and agent-readable project.
//!
//! ```text
//! gauge 1
//! project name="Short Film"
//!
//! media m1 path="A001_C003.mov" rate=23.976 tc=14:22:31:05 dur=00:04:12:00 video=3840x2160 audio=2ch@48000
//!
//! sequence s1 name="Main" rate=23.976 size=1920x1080 audio=48000 start=01:00:00:00
//!   world frame=metric_y_up seconds=6.5
//!     physics
//!       media_source bg kind=backdrop_plate media=m1 start=0fl dur=4586400000fl
//!     output
//!       overlay title1 kind=title stage=post_grade start=705600000fl dur=1411200000fl text="Day One"
//! ```
//!
//! Printing is deterministic and omits defaults, so a document diff is an edit diff.

use crate::lex::{lex, Arg, Atom, Line};
use crate::text::{number, quote, Clock, Fields};
use gauge_model::time::parse_timecode;
use gauge_model::{
    validate, AudioInfo, Catalog, Diagnostic, Id, Media, Project, Rate, Sequence, Synced, Time,
    TimeWarp, VideoInfo, WarpInterp, WarpKnot,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

pub const VERSION: u32 = 1;

/// A parsed, valid project and any warnings about it.
#[derive(Clone, Debug, PartialEq)]
pub struct Document {
    pub project: Project,
    pub warnings: Vec<Diagnostic>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrintOptions {
    /// Append comments with sequence duration, for agents and readers. Parsing ignores them.
    pub annotate: bool,
}

/// A keyed parameter as its document writes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Written {
    pub sequence: String,
    pub clip: String,
    pub param: String,
    /// The `{…}` group, character for character.
    pub text: String,
}

/// Every line of a text as the lexer takes it apart: each of its words with the key it is
/// given under, if any, and what it says, which is nothing for a `{…}` group.
pub fn words_as_lexed(text: &str) -> Vec<Vec<(Option<String>, Option<String>)>> {
    let Ok(lines) = lex(text) else {
        return Vec::new();
    };
    lines
        .into_iter()
        .map(|line| {
            line.args
                .into_iter()
                .map(|arg| {
                    let said = match arg.value {
                        Atom::Word(word) | Atom::Str(word) => Some(word),
                        Atom::Group(_) => None,
                    };
                    (arg.key, said)
                })
                .collect()
        })
        .collect()
}

/// Every keyed `{…}` parameter written on Layer-E output lines in a document.
pub fn keyed_as_written(text: &str) -> Vec<Written> {
    let Ok(lines) = lex(text) else {
        return Vec::new();
    };
    let sources: Vec<&str> = text.lines().collect();
    let word = |arg: Option<&Arg>| match arg {
        Some(Arg {
            key: None,
            value: Atom::Word(word),
            ..
        }) => Some(word.clone()),
        _ => None,
    };
    let mut written = Vec::new();
    let mut sequence: Option<String> = None;
    for line in &lines {
        let head = word(line.args.first());
        if line.depth == 0 {
            sequence = (head.as_deref() == Some("sequence"))
                .then(|| word(line.args.get(1)))
                .flatten();
            continue;
        }
        let Some(seq) = &sequence else {
            continue;
        };
        let Some(id) = word(line.args.get(1)) else {
            continue;
        };
        if matches!(
            head.as_deref(),
            Some("cut" | "optical_op" | "audio_op" | "overlay")
        ) {
            written.extend(
                groups_as_written(line, sources.get(line.number - 1).copied().unwrap_or(""))
                    .into_iter()
                    .map(|(param, text)| Written {
                        sequence: seq.clone(),
                        clip: id.clone(),
                        param,
                        text,
                    }),
            );
        }
    }
    written
}

/// Each `key={…}` of `line`, with the group as `source` (the line's own text) writes it.
fn groups_as_written(line: &Line, source: &str) -> Vec<(String, String)> {
    let source: Vec<char> = source.trim_end_matches('\r').chars().collect();
    line.args
        .iter()
        .filter_map(|arg| {
            let (Some(param), Atom::Group(_)) = (&arg.key, &arg.value) else {
                return None;
            };
            let open = arg.column - 1 + param.chars().count() + 1;
            let close = (open..source.len()).find(|at| source[*at] == '}')?;
            Some((param.clone(), source[open..=close].iter().collect()))
        })
        .collect()
}

/// Every keyed `{…}` parameter written on `output` lines in an expanded script.
pub fn keyed_as_a_script_writes(script: &str) -> Vec<(usize, String, String, String)> {
    let Ok(lines) = lex(script) else {
        return Vec::new();
    };
    let sources: Vec<&str> = script.lines().collect();
    let mut written = Vec::new();
    for line in &lines {
        let [Arg {
            key: None,
            value: Atom::Word(head),
            ..
        }, Arg {
            key: None,
            value: Atom::Word(_),
            ..
        }, Arg {
            key: None,
            value: Atom::Word(target),
            ..
        }, ..] = line.args.as_slice()
        else {
            continue;
        };
        if head != "output" {
            continue;
        }
        written.extend(
            groups_as_written(line, sources.get(line.number - 1).copied().unwrap_or(""))
                .into_iter()
                .map(|(param, text)| (line.number, target.clone(), param, text)),
        );
    }
    written
}

/// What a document holds as far as it can be read, and everything wrong with it.
pub fn parse_document_as_far_as_read(
    text: &str,
    catalog: &Catalog,
) -> Result<(Project, Vec<Diagnostic>), Vec<Diagnostic>> {
    let lines = lex(text)?;
    let mut parser = Parser {
        project: Project::default(),
        lines: HashMap::new(),
        errors: Vec::new(),
        unread: HashSet::new(),
        opens: false,
    };
    parser.headers(&lines);
    if !parser.opens {
        return Err(parser.errors);
    }
    parser.bodies(&lines);
    let mut errors = std::mem::take(&mut parser.errors);
    errors.extend(
        validate(&parser.project, catalog)
            .into_iter()
            .filter(Diagnostic::is_error)
            .map(|diagnostic| {
                match diagnostic
                    .entity
                    .as_ref()
                    .and_then(|id| parser.lines.get(id))
                {
                    Some(line) => diagnostic.at(*line, 1),
                    None => diagnostic,
                }
            }),
    );
    Ok((parser.project, errors))
}

/// Parse a document and run validation, returning the parsed [`Project`] alongside validation
/// errors and warnings (only syntax/lex errors return `Err`).
pub fn parse_document_relaxed(
    text: &str,
    catalog: &Catalog,
) -> Result<(Project, Vec<Diagnostic>, Vec<Diagnostic>), Vec<Diagnostic>> {
    let lines = lex(text)?;
    let mut parser = Parser {
        project: Project::default(),
        lines: HashMap::new(),
        errors: Vec::new(),
        unread: HashSet::new(),
        opens: false,
    };
    parser.headers(&lines);
    if parser.errors.is_empty() {
        parser.bodies(&lines);
    }
    if !parser.errors.is_empty() {
        return Err(parser.errors);
    }
    let (errors, warnings): (Vec<_>, Vec<_>) = validate(&parser.project, catalog)
        .into_iter()
        .map(|diagnostic| {
            match diagnostic
                .entity
                .as_ref()
                .and_then(|id| parser.lines.get(id))
            {
                Some(line) => diagnostic.at(*line, 1),
                None => diagnostic,
            }
        })
        .partition(Diagnostic::is_error);
    Ok((parser.project, errors, warnings))
}

/// Parse and validate a document. Errors carry line and column.
pub fn parse_document(text: &str, catalog: &Catalog) -> Result<Document, Vec<Diagnostic>> {
    let (project, errors, warnings) = parse_document_relaxed(text, catalog)?;
    if errors.is_empty() {
        Ok(Document { project, warnings })
    } else {
        Err(errors)
    }
}

struct Parser {
    project: Project,
    lines: HashMap<Id, usize>,
    errors: Vec<Diagnostic>,
    unread: HashSet<usize>,
    opens: bool,
}

type Step<T = ()> = Result<T, Diagnostic>;

fn keyword(line: &Line) -> &str {
    match line.args.first().map(|arg| (&arg.key, &arg.value)) {
        Some((None, Atom::Word(word))) => word,
        _ => "",
    }
}

impl Parser {
    fn record(&mut self, id: &Id, line: &Line) {
        self.lines.entry(id.clone()).or_insert(line.number);
    }

    /// First pass: the header, project, media, and sequence lines.
    fn headers(&mut self, lines: &[Line]) {
        let Some(first) = lines.first() else {
            self.errors
                .push(Diagnostic::error("syntax", "empty document; start with `gauge 1`").at(1, 1));
            return;
        };
        if keyword(first) != "gauge" || first.args.len() != 2 || first.depth != 0 {
            self.errors
                .push(first.error(1, "a document starts with `gauge 1`"));
            return;
        }
        match &first.args[1].value {
            Atom::Word(version) if version == &VERSION.to_string() => self.opens = true,
            _ => self.errors.push(first.error(
                first.args[1].column,
                format!("this reader understands `gauge {VERSION}`"),
            )),
        }
        for line in &lines[1..] {
            if line.depth != 0 {
                continue;
            }
            let step = match keyword(line) {
                "project" => self.project_line(line),
                "media" => self.media_line(line),
                "sequence" => self.sequence_line(line),
                "gauge" => Err(line.error(1, "`gauge` appears only once, on the first line")),
                other => Err(line.error(
                    1,
                    format!("expected project, media, or sequence, not `{other}`"),
                )),
            };
            if let Err(error) = step {
                self.unread.insert(line.number);
                self.errors.push(error);
            }
        }
    }

    fn project_line(&mut self, line: &Line) -> Step {
        let mut fields = Fields::new(line)?;
        if let Some(name) = fields.take_text("name")? {
            self.project.name = name.to_owned();
        }
        if let Some(retired) = fields.take_ids("retired")? {
            self.project.retired.extend(retired);
        }
        fields.finish(1)
    }

    fn media_line(&mut self, line: &Line) -> Step {
        let mut fields = Fields::new(line)?;
        let id = fields.id(1, "a media id")?;
        let media = media_fields(&mut fields, id)?;
        fields.finish(2)?;
        self.record(&media.id, line);
        self.project.media.push(media);
        Ok(())
    }

    fn sequence_line(&mut self, line: &Line) -> Step {
        let mut fields = Fields::new(line)?;
        let id = fields.id(1, "a sequence id")?;
        let sequence = sequence_fields(&mut fields, id)?;
        fields.finish(2)?;
        self.record(&sequence.id, line);
        self.project.sequences.push(sequence);
        Ok(())
    }

    /// Second pass: media making steps, sequence worlds (Layer-P + Layer-E), and warps.
    fn bodies(&mut self, lines: &[Line]) {
        let mut sequence: Option<usize> = None;
        let mut world: Option<crate::world::Body> = None;
        let mut sequence_count = 0;
        let mut media: Option<usize> = None;
        let mut media_count = 0;
        let mut made: Vec<String> = Vec::new();
        for line in &lines[1..] {
            if line.depth <= 1 {
                world = None;
            }
            let result = match (line.depth, keyword(line)) {
                (depth @ 2..=3, _) if world.is_some() => match sequence {
                    Some(s) => {
                        let body = world.as_mut().expect("the guard checked a world is open");
                        let open = self.project.sequences[s]
                            .world
                            .as_mut()
                            .expect("a world's body is read only once its line is");
                        body.line(open, line, depth - 1)
                    }
                    None => Err(line.error(1, "a world's lines belong under a sequence")),
                },
                (0, "sequence") => {
                    sequence = (!self.unread.contains(&line.number)).then(|| {
                        sequence_count += 1;
                        sequence_count - 1
                    });
                    media = None;
                    Ok(())
                }
                (0, "media") => {
                    sequence = None;
                    media = (!self.unread.contains(&line.number)).then(|| {
                        media_count += 1;
                        media_count - 1
                    });
                    made.clear();
                    Ok(())
                }
                (0, _) => {
                    sequence = None;
                    media = None;
                    Ok(())
                }
                (1, word) if media.is_some() => {
                    if crate::making::starts(word) {
                        crate::making::read(line, 0, &made).map(|step| {
                            made.push(step.makes().to_owned());
                            let open = media.expect("the match guard checked a media is open");
                            self.project.media[open].steps.push(step);
                        })
                    } else {
                        Err(line.error(
                            1,
                            format!(
                                "under a media come the steps that make its file, `render`, `generate`, or `join`, not `{word}`"
                            ),
                        ))
                    }
                }
                (1, word) => match sequence {
                    None => Err(line.error(
                        1,
                        "indented lines belong under a sequence, or under a media as the steps that make it",
                    )),
                    Some(s) => match word {
                        "world" => self.world_line(s, line).map(|()| {
                            world = Some(crate::world::Body::default());
                        }),
                        "warp" => self.warp_line(s, line),
                        other => Err(line.error(1, format!("expected world or warp, not `{other}`"))),
                    },
                },
                _ => Err(line.error(1, "unexpected indentation outside a `world` block")),
            };
            if let Err(error) = result {
                self.errors.push(error);
            }
        }
    }

    fn world_line(&mut self, s: usize, line: &Line) -> Step {
        if self.project.sequences[s].world.is_some() {
            return Err(line.error(1, "a sequence has at most one `world` block"));
        }
        let world = crate::world::read_header(line, 1)?;
        self.project.sequences[s].world = Some(world);
        Ok(())
    }

    fn warp_line(&mut self, s: usize, line: &Line) -> Step {
        let clock = Clock::of_sequence(&self.project.sequences[s]);
        let fields = Fields::new(line)?;
        let warp = parse_warp_fields(fields, line, &clock, 1)?;
        let slot = &mut self.project.sequences[s].warp;
        *slot = Some(match slot.take() {
            Some(existing) => existing.then(warp),
            None => warp,
        });
        Ok(())
    }
}

/// `path= rate= [tc=] dur= [video= [alpha=] [bits=] [color=]] [audio=] [reel=] [recipe=] [sync=]`.
pub(crate) fn media_fields(fields: &mut Fields<'_>, id: Id) -> Result<Media, Diagnostic> {
    let line = fields.line();
    let path = fields
        .require("path")
        .and_then(|arg| fields.text(arg))?
        .to_owned();
    let rate = fields
        .take_with("rate", |text| Rate::parse(text).map_err(|e| e.to_string()))?
        .ok_or_else(|| {
            line.error(
                1,
                "missing `rate=`; `look` with `file` gives the whole line",
            )
        })?;
    let (start, drop_frame) = fields
        .take_with("tc", |text| {
            parse_timecode(text, rate).map_err(|e| e.to_string())
        })?
        .unwrap_or((Time::ZERO, false));
    let clock = Clock {
        rate,
        origin: start,
        drop_frame,
    };
    let duration = fields
        .take_with("dur", |text| clock.duration(text))?
        .ok_or_else(|| line.error(1, "missing `dur=`"))?;
    let size = fields.take_with("video", parse_size)?;
    let alpha = fields.take_bool("alpha")?.unwrap_or(false);
    if alpha && size.is_none() {
        return Err(line.error(1, "`alpha=` needs `video=`"));
    }
    let bits = fields.take_with("bits", |text| match text {
        "8" | "10" | "12" | "16" => text.parse::<u8>().map_err(|error| error.to_string()),
        _ => Err(format!("`{text}` is not 8, 10, 12, or 16 bits")),
    })?;
    let color = fields.take_with("color", |text| {
        gauge_model::ColorSpace::from_id(text).ok_or_else(|| {
            let known: Vec<&str> = gauge_model::ColorSpace::ALL
                .iter()
                .map(|space| space.id())
                .collect();
            format!(
                "unknown color space `{text}`; use one of {}",
                known.join(", ")
            )
        })
    })?;
    if (bits.is_some() || color.is_some()) && size.is_none() {
        return Err(line.error(1, "`bits=` and `color=` need `video=`"));
    }
    let video = size.map(|(width, height)| VideoInfo {
        width,
        height,
        alpha,
        bits: bits.unwrap_or(8),
        color: color.unwrap_or_default(),
    });
    let audio = fields.take_with("audio", parse_audio)?;
    let reel = fields.take_text("reel")?.map(str::to_owned);
    let recipe = fields.take_text("recipe")?.map(str::to_owned);
    if recipe
        .as_deref()
        .is_some_and(|recipe| recipe.trim().is_empty())
    {
        return Err(line.error(1, "`recipe=` names no file; leave it out instead"));
    }
    let sync = fields.take_with("sync", parse_synced)?;
    if sync.as_ref().is_some_and(|sync| sync.with == id) {
        return Err(line.error(1, "`sync=` names the media's own id"));
    }
    Ok(Media {
        id,
        path,
        rate,
        drop_frame,
        start,
        duration,
        video,
        audio,
        reel,
        recipe,
        steps: Vec::new(),
        sync,
    })
}

/// A media's `sync=`: another recording of the same thing and where this one begins in it,
/// `m1@1.5s`, or `m1@-0.25s` where this one began first.
pub(crate) fn parse_synced(text: &str) -> Result<Synced, String> {
    let shape = || {
        format!(
            "`{text}` is not a media and where this one begins in it, in seconds, as in `m1@1.5s` or `m1@-0.25s`"
        )
    };
    let (with, at) = text.split_once('@').ok_or_else(shape)?;
    let with = Id::new(with).map_err(|error| error.to_string())?;
    let at = if let Some(flicks) = at.strip_suffix("fl") {
        Time::from_flicks(flicks.parse().map_err(|_| shape())?)
    } else {
        let seconds: f64 = at
            .strip_suffix('s')
            .and_then(|seconds| seconds.parse().ok())
            .ok_or_else(shape)?;
        Time::from_seconds(seconds).ok_or_else(shape)?
    };
    if !at.in_range() {
        return Err(format!("`{text}` is outside the supported range"));
    }
    Ok(Synced { with, at })
}

/// A media's `sync=` as documents write it.
pub(crate) fn print_synced(sync: &Synced) -> String {
    const MILLISECOND: i64 = gauge_model::time::FLICKS_PER_SECOND / 1000;
    let flicks = sync.at.flicks();
    if flicks % MILLISECOND == 0 {
        format!("{}@{}s", sync.with, (flicks / MILLISECOND) as f64 / 1000.0)
    } else {
        format!("{}@{flicks}fl", sync.with)
    }
}

/// A sequence's `color=`: Rec.709 or an HDR signal, which is what a finished file can be.
pub(crate) fn parse_sequence_color(text: &str) -> Result<gauge_model::ColorSpace, String> {
    use gauge_model::ColorSpace;
    match ColorSpace::from_id(text) {
        Some(color @ (ColorSpace::Rec709 | ColorSpace::Rec2100Pq | ColorSpace::Rec2100Hlg)) => {
            Ok(color)
        }
        _ => Err(format!(
            "`{text}` is not a sequence color; use rec709, rec2100-pq, or rec2100-hlg"
        )),
    }
}

/// `metres=`: how many metres a frame height is, a number above 0.
pub(crate) fn parse_metres(text: &str) -> Result<f64, String> {
    text.parse::<f64>()
        .ok()
        .filter(|metres| metres.is_finite() && *metres > 0.0)
        .ok_or_else(|| format!("`{text}` is not a number of metres above 0"))
}

/// `[name=] rate= size= [audio=] [color=] [metres=] [start=]`.
pub(crate) fn sequence_fields(fields: &mut Fields<'_>, id: Id) -> Result<Sequence, Diagnostic> {
    let line = fields.line();
    let name = fields.take_text("name")?.unwrap_or_default().to_owned();
    let rate = fields
        .take_with("rate", |text| Rate::parse(text).map_err(|e| e.to_string()))?
        .ok_or_else(|| line.error(1, "missing `rate=`"))?;
    let (width, height) = fields
        .take_with("size", parse_size)?
        .ok_or_else(|| line.error(1, "missing `size=`"))?;
    let sample_rate = fields
        .take_with("audio", parse_sample_rate)?
        .unwrap_or(48_000);
    let color = fields
        .take_with("color", parse_sequence_color)?
        .unwrap_or_default();
    let (start, drop_frame) = fields
        .take_with("start", |text| {
            parse_timecode(text, rate).map_err(|e| e.to_string())
        })?
        .unwrap_or((Time::ZERO, false));
    let metres = fields.take_with("metres", parse_metres)?;
    Ok(Sequence {
        metres,
        id,
        name,
        rate,
        drop_frame,
        width,
        height,
        sample_rate,
        color,
        start,
        world: None,
        warp: None,
    })
}

pub(crate) fn parse_sample_rate(text: &str) -> Result<u32, String> {
    text.parse()
        .map_err(|_| format!("`{text}` is not a sample rate"))
}

pub(crate) fn parse_size(text: &str) -> Result<(u32, u32), String> {
    let invalid = || format!("`{text}` is not a size like 1920x1080");
    let (width, height) = text.split_once('x').ok_or_else(invalid)?;
    Ok((
        width.parse().map_err(|_| invalid())?,
        height.parse().map_err(|_| invalid())?,
    ))
}

pub(crate) fn parse_audio(text: &str) -> Result<AudioInfo, String> {
    let invalid = || format!("`{text}` is not an audio format like 2ch@48000");
    let (channels, rate) = text.split_once("ch@").ok_or_else(invalid)?;
    Ok(AudioInfo {
        channels: channels.parse().map_err(|_| invalid())?,
        sample_rate: rate.parse().map_err(|_| invalid())?,
    })
}

// ---- printing ---------------------------------------------------------------

pub fn print_document(project: &Project, _catalog: &Catalog, options: PrintOptions) -> String {
    let mut out = String::new();
    writeln!(out, "gauge {VERSION}").expect("writing to a String cannot fail");
    write!(out, "project name={}", quote(&project.name)).expect("writing to a String cannot fail");
    if !project.retired.is_empty() {
        let retired: Vec<&str> = project.retired.iter().map(Id::as_str).collect();
        write!(out, " retired={}", retired.join(",")).expect("writing to a String cannot fail");
    }
    out.push('\n');
    if !project.media.is_empty() {
        out.push('\n');
        for media in &project.media {
            out.push_str(&media_line(media));
            out.push('\n');
            for step in &media.steps {
                writeln!(out, "  {}", crate::making::print_step(step))
                    .expect("writing to a String cannot fail");
            }
        }
    }
    for sequence in &project.sequences {
        out.push('\n');
        print_sequence(&mut out, sequence, options);
    }
    out
}

pub(crate) fn media_line(media: &Media) -> String {
    let clock = Clock::of_media(media);
    let mut line = format!(
        "media {} path={} rate={}",
        media.id,
        quote(&media.path),
        media.rate
    );
    if media.start != Time::ZERO || media.drop_frame {
        write!(line, " tc={}", clock.print_position(Time::ZERO))
            .expect("writing to a String cannot fail");
    }
    write!(line, " dur={}", clock.print_duration(media.duration))
        .expect("writing to a String cannot fail");
    if let Some(video) = media.video {
        write!(line, " video={}x{}", video.width, video.height)
            .expect("writing to a String cannot fail");
        if video.alpha {
            line.push_str(" alpha=true");
        }
        if video.bits != 8 {
            write!(line, " bits={}", video.bits).expect("writing to a String cannot fail");
        }
        if video.color != gauge_model::ColorSpace::default() {
            write!(line, " color={}", video.color.id()).expect("writing to a String cannot fail");
        }
    }
    if let Some(audio) = media.audio {
        write!(line, " audio={}ch@{}", audio.channels, audio.sample_rate)
            .expect("writing to a String cannot fail");
    }
    if let Some(reel) = &media.reel {
        write!(line, " reel={}", quote(reel)).expect("writing to a String cannot fail");
    }
    if let Some(recipe) = &media.recipe {
        write!(line, " recipe={}", quote(recipe)).expect("writing to a String cannot fail");
    }
    if let Some(sync) = &media.sync {
        write!(line, " sync={}", print_synced(sync)).expect("writing to a String cannot fail");
    }
    line
}

pub(crate) fn sequence_line(sequence: &Sequence) -> String {
    let clock = Clock::of_sequence(sequence);
    let color = if sequence.color == gauge_model::ColorSpace::default() {
        String::new()
    } else {
        format!(" color={}", sequence.color.id())
    };
    let metres = sequence
        .metres
        .map(|metres| format!(" metres={}", number(metres)))
        .unwrap_or_default();
    format!(
        "sequence {} name={} rate={} size={}x{} audio={}{color}{metres} start={}",
        sequence.id,
        quote(&sequence.name),
        sequence.rate,
        sequence.width,
        sequence.height,
        sequence.sample_rate,
        clock.print_position(Time::ZERO)
    )
}

fn print_sequence(out: &mut String, sequence: &Sequence, options: PrintOptions) {
    let clock = Clock::of_sequence(sequence);
    out.push_str(&sequence_line(sequence));
    if options.annotate {
        write!(
            out,
            "  # duration {}",
            clock.print_duration(sequence.duration())
        )
        .expect("writing to a String cannot fail");
    }
    out.push('\n');
    if let Some(world) = &sequence.world {
        crate::world::print_world(out, world, 1);
    }
    if let Some(warp) = &sequence.warp {
        print_warp(out, &clock, warp);
    }
}

fn print_warp_time(clock: &Clock, time: Time) -> String {
    let neg = if time.is_negative() { "-" } else { "" };
    match clock.rate.frames_exact(time.abs()) {
        Some(frames) => format!("{neg}{frames}f"),
        None => format!("{neg}{}fl", time.abs().flicks()),
    }
}

pub(crate) fn parse_warp_fields(
    mut fields: Fields<'_>,
    line: &Line,
    clock: &Clock,
    start_index: usize,
) -> Result<TimeWarp, Diagnostic> {
    let kind = match fields.positional().get(start_index) {
        Some(Arg {
            value: Atom::Word(word),
            ..
        }) => Some(word.as_str()),
        Some(arg) => {
            return Err(fields.error(
                arg,
                "expected `bullet_time`, `rewind`, or `knots={...}` after `warp`",
            ));
        }
        None => None,
    };
    let parse_f64 = |text: &str| -> Result<f64, String> {
        let v: f64 = text
            .parse()
            .map_err(|_| format!("`{text}` is not a number"))?;
        if !v.is_finite() {
            return Err(format!("`{text}` must be finite"));
        }
        Ok(v)
    };
    match kind {
        Some("bullet_time") => {
            let at = fields
                .take_with("at", |text| clock.position(text))?
                .ok_or_else(|| line.error(1, "`warp bullet_time` requires `at=`"))?;
            let dur = fields
                .take_with("dur", |text| clock.duration(text))?
                .ok_or_else(|| line.error(1, "`warp bullet_time` requires `dur=`"))?;
            let ramp = fields
                .take_with("ramp", |text| clock.duration(text))?
                .unwrap_or(Time::ZERO);
            fields.finish(start_index + 1)?;
            TimeWarp::bullet_time(at, dur, ramp).ok_or_else(|| {
                line.error(1, "invalid `warp bullet_time` (dur and ramp must be >= 0)")
            })
        }
        Some("rewind") => {
            let at = fields
                .take_with("at", |text| clock.position(text))?
                .ok_or_else(|| line.error(1, "`warp rewind` requires `at=`"))?;
            let dur = fields
                .take_with("dur", |text| clock.duration(text))?
                .ok_or_else(|| line.error(1, "`warp rewind` requires `dur=`"))?;
            let speed = fields.take_with("speed", parse_f64)?.unwrap_or(1.0);
            let resume = fields.take_with("resume", parse_f64)?.unwrap_or(1.0);
            fields.finish(start_index + 1)?;
            TimeWarp::rewind(at, dur, speed, resume).ok_or_else(|| {
                line.error(1, "invalid `warp rewind` (dur > 0 and speed > 0 required)")
            })
        }
        None => {
            let knots_arg = fields.require("knots")?;
            let words = match &knots_arg.value {
                Atom::Group(words) => words,
                _ => {
                    return Err(fields.error(
                        knots_arg,
                        "`knots=` takes a braced list like `{0f->0f 24f->24f 48f->24f}`",
                    ));
                }
            };
            let mut knots = Vec::with_capacity(words.len());
            for token in words {
                let (lhs, rhs_full) = token.split_once("->").ok_or_else(|| {
                    fields.error(
                        knots_arg,
                        format!(
                            "invalid warp knot `{token}`: expected `<obs>-><world>` (optional `@linear|@smooth|@step`)"
                        ),
                    )
                })?;
                let (rhs, interp) = match rhs_full.split_once('@') {
                    Some((w, "linear")) => (w, WarpInterp::Linear),
                    Some((w, "hold" | "step")) => (w, WarpInterp::Hold),
                    Some((w, "ease_in")) => (w, WarpInterp::QuadEaseIn),
                    Some((w, "ease_out")) => (w, WarpInterp::QuadEaseOut),
                    Some((w, "smoothstep" | "smooth")) => (w, WarpInterp::Smoothstep),
                    Some((_, bad)) => {
                        return Err(fields.error(
                            knots_arg,
                            format!(
                                "unknown warp interpolation `@{bad}`: use `@linear`, `@hold`, `@ease_in`, `@ease_out`, or `@smoothstep`"
                            ),
                        ));
                    }
                    None => (rhs_full, WarpInterp::Linear),
                };
                let obs = clock
                    .delta(lhs)
                    .map_err(|msg| fields.error(knots_arg, msg))?;
                let world = clock
                    .delta(rhs)
                    .map_err(|msg| fields.error(knots_arg, msg))?;
                knots.push(WarpKnot::new(obs, world, interp));
            }
            let before = fields.take_with("before", parse_f64)?.unwrap_or(1.0);
            let after = fields.take_with("after", parse_f64)?.unwrap_or(1.0);
            fields.finish(start_index)?;
            TimeWarp::piecewise(knots, before, after).ok_or_else(|| {
                line.error(
                    1,
                    "invalid `warp knots`: need >= 1 knot with strictly increasing observer times",
                )
            })
        }
        Some(other) => Err(line.error(
            1,
            format!(
                "unknown warp `{other}`: use `warp bullet_time`, `warp rewind`, or `warp knots={{...}}`"
            ),
        )),
    }
}

pub(crate) fn print_warp_commands(clock: &Clock, warp: &TimeWarp) -> Vec<String> {
    let mut lines = Vec::new();
    collect_warp_commands(clock, warp, &mut lines);
    lines
}

fn collect_warp_commands(clock: &Clock, warp: &TimeWarp, out: &mut Vec<String>) {
    match warp {
        TimeWarp::Identity => {}
        TimeWarp::Composed { inner, outer } => {
            collect_warp_commands(clock, inner, out);
            collect_warp_commands(clock, outer, out);
        }
        TimeWarp::Piecewise {
            knots,
            before_rate,
            after_rate,
        } => {
            if knots.is_empty() {
                return;
            }
            let mut line = String::from("warp knots={");
            for (idx, knot) in knots.iter().enumerate() {
                if idx > 0 {
                    line.push(' ');
                }
                let obs = print_warp_time(clock, knot.obs);
                let world = print_warp_time(clock, knot.world);
                let suffix = match knot.interp {
                    WarpInterp::Linear => "",
                    WarpInterp::Hold => "@hold",
                    WarpInterp::QuadEaseIn => "@ease_in",
                    WarpInterp::QuadEaseOut => "@ease_out",
                    WarpInterp::Smoothstep => "@smoothstep",
                };
                write!(line, "{obs}->{world}{suffix}").expect("writing to a String cannot fail");
            }
            line.push('}');
            if (*before_rate - 1.0).abs() > 1e-12 {
                write!(line, " before={}", number(*before_rate))
                    .expect("writing to a String cannot fail");
            }
            if (*after_rate - 1.0).abs() > 1e-12 {
                write!(line, " after={}", number(*after_rate))
                    .expect("writing to a String cannot fail");
            }
            out.push(line);
        }
    }
}

fn print_warp(out: &mut String, clock: &Clock, warp: &TimeWarp) {
    for line in print_warp_commands(clock, warp) {
        writeln!(out, "  {line}").expect("writing to a String cannot fail");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"gauge 1
project name="Short Film"

media m1 path="footage/A001_C003.mov" rate=23.976 tc=14:22:31:05 dur=00:04:12:00 video=3840x2160 audio=2ch@48000 reel="A001"
media m2 path="music.wav" rate=23.976 dur=00:03:00:00 audio=2ch@48000

sequence s1 name="Main Edit" rate=23.976 size=1920x1080 audio=48000 start=01:00:00:00
  world frame=metric_y_up seconds=6
    physics
      media_source bg kind=backdrop_plate media=m1 start=0 dur=4233600000
      media_source bed kind=audio_bed media=m2 start=0 dur=4233600000 gain=-3
    output
      overlay title1 kind=title stage=post_grade start=705600000 dur=1411200000 text="Day One"
      overlay cap1 kind=subtitle stage=post_grade start=705600000 dur=1411200000 text="Where are we?"
"#;

    #[test]
    fn canonical_documents_round_trip_exactly() {
        let document =
            parse_document(SAMPLE, Catalog::builtin()).unwrap_or_else(|e| panic!("{e:#?}"));
        assert_eq!(document.warnings, vec![]);
        let printed = print_document(
            &document.project,
            Catalog::builtin(),
            PrintOptions::default(),
        );
        let again = parse_document(&printed, Catalog::builtin()).unwrap();
        assert_eq!(again.project, document.project);
        assert_eq!(
            print_document(&again.project, Catalog::builtin(), PrintOptions::default()),
            printed
        );
    }

    #[test]
    fn annotated_documents_parse_back_to_the_same_project() {
        let project = parse_document(SAMPLE, Catalog::builtin()).unwrap().project;
        let annotated = print_document(
            &project,
            Catalog::builtin(),
            PrintOptions { annotate: true },
        );
        assert!(annotated.contains("# duration "));
        assert_eq!(
            parse_document(&annotated, Catalog::builtin())
                .unwrap()
                .project,
            project
        );
    }

    #[test]
    fn retired_nle_and_daw_syntax_is_rejected() {
        for retired in [
            "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=1280x720\n  track V1 video\n",
            "gauge 1\nproject name=\"m\"\nsequence s1 rate=24 size=1280x720\n  marker mk1 at=0f\n",
            "gauge 1\nproject name=\"b\"\nsequence s1 rate=24 size=1280x720\n  bus b1\n",
            "gauge 1\nproject name=\"k\"\nsequence s1 rate=24 size=1280x720\n  tempo bpm=120\n",
        ] {
            assert!(
                parse_document(retired, Catalog::builtin()).is_err(),
                "{retired}"
            );
        }
    }

    #[test]
    fn warp_dsl_bullet_time_rewind_and_knots_round_trip() {
        let cases = [
            "gauge 1\nproject name=\"bt\"\nsequence s1 rate=24 size=1280x720\n  warp bullet_time at=24f dur=24f ramp=4f\n",
            "gauge 1\nproject name=\"rw\"\nsequence s1 rate=24 size=1280x720\n  warp rewind at=48f dur=24f speed=1.5 resume=1\n",
            "gauge 1\nproject name=\"kn\"\nsequence s1 rate=24 size=1280x720\n  warp knots={0f->0f 24f->24f@smooth 48f->24f@step 72f->48f} before=0.5 after=2\n",
        ];
        for src in cases {
            let parsed = parse_document(src, Catalog::builtin())
                .unwrap_or_else(|e| panic!("failed to parse `{src}`: {e:?}"));
            let warp = parsed.project.sequences[0]
                .warp
                .clone()
                .expect("warp parsed");
            let printed =
                print_document(&parsed.project, Catalog::builtin(), PrintOptions::default());
            assert!(printed.contains("  warp knots={"), "printed:\n{printed}");
            let reparsed = parse_document(&printed, Catalog::builtin())
                .unwrap_or_else(|e| panic!("failed to reparse:\n{printed}\n{e:?}"));
            assert_eq!(reparsed.project.sequences[0].warp, Some(warp));
        }
    }

    #[test]
    fn composed_time_warp_round_trips_losslessly() {
        let mut parsed = parse_document(
            "gauge 1\nproject name=\"warp_rt\"\nsequence s1 rate=24 size=1280x720 audio=48000\n",
            Catalog::builtin(),
        )
        .expect("parse base doc");
        let w1 = TimeWarp::bullet_time(
            Time::from_seconds(1.0).unwrap(),
            Time::from_seconds(0.5).unwrap(),
            Time::from_seconds(0.25).unwrap(),
        )
        .unwrap();
        let w2 = TimeWarp::rewind(
            Time::from_seconds(2.0).unwrap(),
            Time::from_seconds(0.5).unwrap(),
            0.5,
            1.0,
        )
        .unwrap();
        let composed = w1.then(w2);
        parsed.project.sequences[0].warp = Some(composed.clone());

        let printed = print_document(&parsed.project, Catalog::builtin(), PrintOptions::default());
        assert_eq!(printed.matches("  warp knots=").count(), 2);
        let reparsed = parse_document(&printed, Catalog::builtin()).unwrap();
        let got = reparsed.project.sequences[0].warp.as_ref().unwrap();
        for step in 0..=20 {
            let t = step as f64 * 0.15;
            assert!((composed.eval_seconds(t) - got.eval_seconds(t)).abs() < 1e-6);
        }
    }
}
