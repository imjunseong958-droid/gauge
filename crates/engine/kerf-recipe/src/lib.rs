//! How a media's file is made, where Kerf or a model makes it, and the making
//! of it.
//!
//! The steps are the document's own, under the media's line, where an edit
//! writes them ([`kerf_model::making`]):
//!
//! ```text
//! media m3 path="shots/open.mp4" rate=16 dur=65f video=832x480
//!   render s2 {guide.mp4} pass=depth size=832x480 rate=16
//!   generate model=dawn prompt="a boat leaves the harbour at dawn" guide={guide.mp4} seed=7
//! ```
//!
//! They run in order, and the last one writes the media's file:
//!
//! - `render <sequence> {name}` has Kerf draw a sequence of the project,
//!   which is how a guide blocked with Kerf's own clips, cameras, and lights
//!   reaches a model. `size=WxH` and `rate=<fps>` draw it at a model's own
//!   size and rate, not the sequence's: a picture of another shape fills
//!   the size, and what is over is cut off evenly. The file has no sound.
//!   `pass=ids` or `pass=depth` draws, in place of the picture, which clip
//!   each pixel is of or how near it is ([`kerf_compose::Pass`]), written
//!   with no loss in the container the file's extension names. `render`
//!   steps that follow one another and draw the same part of a sequence at
//!   one size and rate are drawn together, as the guides of a model handed a
//!   picture, its depth and its ids are: what is the same in every pass,
//!   each clip's picture and what the camera sees of it, is drawn once a
//!   frame for all of them ([`kerf_compose::Compositor::passes`]).
//! - `generate` asks a model ([`model`]) for the file: what it should show
//!   (`prompt=`), what guides it (`guide=`, `first=`, `last=`, `ref=`), when
//!   it happens (`signal=`, a signal clip of the project: [`signal`]), and
//!   for how long and at what size (`seconds=`, `size=`), with a `seed=`.
//!   `cast=` and `style=` name who and what it shows and how it looks, as
//!   the project says them once for every shot ([`cast`]).
//! - `join` sets files earlier steps made end to end.
//!
//! `{out}` stands for the media's file, and `{name}` for a file a step
//! makes on the way and a later one reads. A file of the project is named
//! from the project's folder.
//!
//! No step names a program or a server. Kerf draws, and a model, or a
//! renderer that is handed its arguments, is reached as the person has set
//! it up in a file of their own, by a [`model::Generator`] the host hands
//! the engine. Kerf runs steps only when a media is asked to be made, never
//! on opening or drawing a project.
//!
//! Each making is a take, kept beside the ones before it; the document says
//! which one the media is ([`mod@takes`]).
//!
//! Before the document held them, steps were written in a recipe, a text
//! file the media's line named (`recipe="shots/open.kerfrecipe"`). Nothing
//! is made from one now. [`carry`] reads one, once, to write its steps
//! under the media; a recipe that runs a program of its own choosing
//! (`run`) has no steps to carry, a document naming none.
//!
//! Where steps are handed about as text, to an editor that shows them or
//! kept with a take, it is as the lines the document writes after one that
//! says what they are ([`steps_text`]).

pub mod cast;
pub mod graph;
pub mod model;
pub mod moves;
pub mod regions;
pub mod shots;
pub mod signal;
pub mod takes;
pub mod text;
pub mod told;

use kerf_compose::Pass;
use kerf_media::error::{EngineError, Result};
use kerf_media::process::sidecar::{self, CancellationToken};
use kerf_model::Media;
use kerf_render::{
    render_passes_with_cancellation, render_program_with_cancellation, RenderOptions,
};
use model::{Generation, Generator, Source};
use moves::Moves;
use signal::Signal;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

pub use graph::{graph, Graph};
pub use shots::{shots, Shot};
pub use takes::{take, takes, unmade, Take, Unmade};
pub use told::{ask_to_stop, told, Going, Told};

/// The first line of a recipe.
const HEADER: &str = "kerf-recipe 1";

/// What stands for the media's file, in an argument.
const OUT: &str = kerf_model::making::OUT;

/// The recipe file `media` names and has not been carried from: its steps are there, and
/// nothing is made from them until they are the document's ([`carry`]).
pub fn uncarried(media: &Media) -> Option<&str> {
    media.recipe.as_deref().filter(|_| media.steps.is_empty())
}

/// Where the takes of `media` are kept: in the folder named for its file, or, for one
/// whose steps are still in a recipe's file, in the one named for the recipe, where the
/// makings of that file put them. `None` for footage, which nothing makes.
pub(crate) fn place_of(directory: &Path, media: &Media) -> Option<Result<takes::Place>> {
    if !media.steps.is_empty() {
        Some(takes::Place::of_media(directory, &media.path))
    } else {
        uncarried(media).map(|recipe| takes::Place::of(directory, recipe, &media.path))
    }
}

/// Steps as text: a line that says what the text is, then each step as the document
/// writes it. It is how steps are handed to what shows them and kept with a take, and
/// [`Recipe::parse`] of it is the steps again. A step's line is its number and one.
pub fn steps_text(steps: &[Step]) -> String {
    let mut text = format!("{HEADER}\n");
    for step in steps {
        text.push_str(&kerf_lang::print_step(step));
        text.push('\n');
    }
    text
}

/// The steps a recipe's text says, as the document holds them under a media. A text
/// with a line the document has no place for is refused: a `run`, which names a program
/// to run, and a `needs`, which says what one reads.
pub fn document_steps(text: &str) -> Result<Vec<kerf_model::making::Step>> {
    let (steps, needs) = steps_of_text(text, None)?;
    match needs.first() {
        Some(file) => Err(EngineError::msg(format!(
            "`needs {file}` is not a step: the steps a document holds are `render`, `generate`, and `join`, and what a sequence they draw reads is found from its clips"
        ))),
        None => Ok(steps),
    }
}

/// The steps a recipe's text says, as the document holds them, and the files its `needs`
/// lines name. With `folder`, the recipe's own from the project's, each file a step names
/// is named from the project's folder as a document names it: `../refs/boat.png` in
/// `shots` is `refs/boat.png`. A `run` is refused: a document names no program.
fn steps_of_text(
    text: &str,
    folder: Option<&Path>,
) -> Result<(Vec<kerf_model::making::Step>, Vec<String>)> {
    use kerf_model::making::Step as Written;
    let mut lines = text
        .lines()
        .enumerate()
        .map(|(index, line)| (index + 1, line.trim()))
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'));
    if !matches!(lines.next(), Some((_, HEADER))) {
        return Err(EngineError::msg(format!(
            "steps as text start with the line `{HEADER}`"
        )));
    }
    let from_project = |file: &str| -> Result<String> {
        match folder {
            Some(folder) => {
                within(folder, file, "file the recipe names").map(|inside| stored(&inside))
            }
            None => Ok(file.to_owned()),
        }
    };
    let mut steps: Vec<Written> = Vec::new();
    let mut needs = Vec::new();
    for (number, line) in lines {
        let wrong = |what: String| EngineError::msg(format!("line {number}: {what}"));
        let words = words(line).map_err(wrong)?;
        match words.first().map(String::as_str) {
            Some("run") => {
                return Err(wrong(format!(
                    "`run {program}` runs a program, and a document names none: the steps it holds are `render`, `generate`, and `join`. Name the program in your generation.json, with `{{out}}` where its file goes ({{\"providers\": {{\"{program}\": {{\"run\": [\"{program}\", …, \"{{out}}\"]}}}}}}), and write this line of the recipe as `generate model={program} … out={{<name>}}`: it is carried then",
                    program = words.get(1).map_or("", String::as_str)
                )))
            }
            Some("needs") => {
                for file in &words[1..] {
                    needs.push(from_project(file)?);
                }
                continue;
            }
            _ => {}
        }
        let made: Vec<String> = steps.iter().map(|step| step.makes().to_owned()).collect();
        let mut step = Written::parse(&words, &made).map_err(wrong)?;
        if let Written::Generate(ask) = &mut step {
            let sources = ask
                .guide
                .iter_mut()
                .chain(ask.guides.iter_mut().map(|(_, source)| source))
                .chain(&mut ask.first)
                .chain(&mut ask.last)
                .chain(&mut ask.references);
            for source in sources {
                if let Some(file) = source.file_mut() {
                    *file = from_project(file)?;
                }
            }
        }
        steps.push(step);
    }
    kerf_model::making::check(&steps).map_err(EngineError::msg)?;
    Ok((steps, needs))
}

/// What carrying a media's recipe into the document comes to: the edit that writes its
/// steps under its line, and what is worth knowing of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Carry {
    /// The recipe the media named, as the document named it.
    pub recipe: String,
    /// The lines of the edit: the media's line without `recipe=`, and a `step` line for
    /// each step, its files named from the project's folder.
    pub script: Vec<String>,
    /// What does not come with it, each as a line for whoever carries it.
    pub notes: Vec<String>,
}

/// Carry the recipe media `id` of `project` names into the document: its `render`,
/// `generate` and `join` lines as steps under the media, each file named from the project's
/// folder in place of the recipe's, and `recipe=` taken off the media's line. Nothing is
/// changed here: what comes back is the edit that does it. The recipe's file is left where
/// it is, and so are its takes, whose folder is the same. A recipe with a `run` is refused:
/// a document names no program, and it goes on being made from its file.
///
/// Once the edit is in the project, [`takes::mark_carried`] has the takes made from the
/// recipe held to the steps it became, so that none is asked for again for being carried.
pub fn carry(project: &kerf_model::Project, directory: &Path, id: &str) -> Result<Carry> {
    let media = project
        .media(id)
        .ok_or_else(|| EngineError::NoMedia(id.to_string()))?;
    if !media.steps.is_empty() {
        return Err(EngineError::msg(format!(
            "media `{id}` has its steps under its line in the document already"
        )));
    }
    let name = uncarried(media).ok_or_else(|| not_made(id))?.to_owned();
    let file = inside_project(directory, &name, "recipe")?;
    let text = std::fs::read_to_string(&file).map_err(|error| {
        EngineError::msg(format!(
            "cannot read the recipe {}: {error}",
            file.display()
        ))
    })?;
    let (steps, needs) = steps_of_text(&text, Some(&folder_of(&name)))
        .map_err(|error| EngineError::msg(format!("{name}: {error}")))?;
    if !steps.iter().any(|step| step.makes() == OUT) {
        return Err(EngineError::msg(format!(
            "{name}: the recipe's last step names no `{{{OUT}}}`, so nothing says where its file goes"
        )));
    }
    let mut notes = Vec::new();
    // What the recipe said it reads beside what its steps name: a mesh a sequence it draws
    // reads is found from the clip; anything else is no longer watched.
    let recipe = Recipe::of_steps(&steps);
    let meshes: Vec<String> = recipe
        .sequences()
        .flat_map(|sequence| takes::mesh_files(project, sequence, recipe.only_filmed(sequence)))
        .collect();
    for file in needs.iter().filter(|file| !meshes.contains(file)) {
        notes.push(format!(
            "`{file}`, which the recipe said it reads (`needs`), is no longer watched: no step of the document reads it, so changing it does not ask for `{id}` again"
        ));
    }
    // The takes a recipe made are in a folder named for the recipe, and those of steps in
    // the document in one named for the media's file: the same, for a shot named as its
    // recipe is.
    let (was, now) = (
        takes::Place::of(directory, &name, &media.path)?.stored(1),
        takes::Place::of_media(directory, &media.path)?.stored(1),
    );
    if was != now {
        notes.push(format!(
            "the takes made so far are kept as `{was}` and those made from now on as `{now}`: the media's file is not named as its recipe is. Have the media be one of its takes first (`kerf takes {id} --use <n>`) and they stay together"
        ));
    }
    let mut line = Media {
        recipe: None,
        ..media.clone()
    };
    line.steps.clear();
    let mut script = vec![kerf_lang::print_op(
        project,
        kerf_model::Catalog::builtin(),
        &kerf_model::Op::ReplaceMedia(line),
    )];
    script.extend(
        steps
            .iter()
            .map(|step| format!("step {id} add {}", kerf_lang::print_step(step))),
    );
    Ok(Carry {
        recipe: name,
        script,
        notes,
    })
}

/// The step lines a script gets to have media `id`, whose steps the document holds, made
/// by `now` in place of `was`, each a recipe's text of them ([`steps_text`]): what a change
/// made to the text, a name set or a step added, comes to as the edit that makes it. One
/// step that differs is that step set; anything else is every step written again.
pub fn step_lines(id: &str, was: &str, now: &str) -> Result<Vec<String>> {
    let (was, now) = (document_steps(was)?, document_steps(now)?);
    let differing: Vec<usize> = (0..was.len().max(now.len()))
        .filter(|index| was.get(*index) != now.get(*index))
        .collect();
    Ok(match differing.as_slice() {
        [] => Vec::new(),
        [one] if was.len() == now.len() => vec![format!(
            "step {id} set {} {}",
            one + 1,
            kerf_lang::print_step(&now[*one])
        )],
        _ => (1..=was.len())
            .rev()
            .map(|number| format!("step {id} remove {number}"))
            .chain(
                now.iter()
                    .map(|step| format!("step {id} add {}", kerf_lang::print_step(step))),
            )
            .collect(),
    })
}

/// The steps that make media `id` of `project`, as text ([`steps_text`]). A media nothing
/// makes is refused, with how one is made; so is one whose steps are still in a recipe's
/// file, with how they are carried.
pub fn written(project: &kerf_model::Project, id: &str) -> Result<String> {
    let media = project
        .media(id)
        .ok_or_else(|| EngineError::NoMedia(id.to_string()))?;
    if media.steps.is_empty() {
        return Err(match uncarried(media) {
            Some(recipe) => not_carried(id, recipe),
            None => not_made(id),
        });
    }
    Ok(steps_text(&media.steps))
}

/// That nothing says how media `id` is made, and how that is said.
fn not_made(id: &str) -> EngineError {
    EngineError::msg(format!(
        "media `{id}` has no steps that make it: write them under it with an edit, `step {id} add render <sequence> {{guide.mp4}}` and `step {id} add generate model=<name> prompt=\"…\" guide={{guide.mp4}}`"
    ))
}

/// That media `id` still has its steps in the recipe file `recipe`, and how they come
/// into the document, where a making reads them.
pub fn not_carried(id: &str, recipe: &str) -> EngineError {
    EngineError::NotCarried {
        media: id.to_owned(),
        recipe: recipe.to_owned(),
    }
}

pub use kerf_model::making::Step;

/// The steps that make a media, read for a making.
#[derive(Clone, Debug, PartialEq)]
pub struct Recipe {
    pub steps: Vec<Step>,
}

impl Recipe {
    /// Read steps from their text ([`steps_text`]). What is wrong is said with its line,
    /// and steps that do not end in the media's file are refused: nothing would say
    /// where it goes.
    pub fn parse(text: &str) -> Result<Self> {
        let steps = document_steps(text)?;
        if steps.is_empty() {
            return Err(EngineError::msg(
                "it has no step: a `render`, a `generate`, or a `join` line",
            ));
        }
        if steps.last().is_some_and(|step| step.makes() != OUT) {
            return Err(EngineError::msg(format!(
                "the last of its steps names no `{{{OUT}}}`, so nothing says where its file goes"
            )));
        }
        Ok(Self { steps })
    }

    /// The steps a document holds under a media.
    pub fn of_steps(steps: &[Step]) -> Self {
        Self {
            steps: steps.to_vec(),
        }
    }

    /// The models its steps ask.
    pub fn models(&self) -> impl Iterator<Item = &str> {
        self.steps.iter().filter_map(|step| match step {
            Step::Generate(ask) => Some(ask.model.as_str()),
            _ => None,
        })
    }

    /// The clips whose way across the frame its steps hand a model, by their ids, each
    /// once.
    pub fn moves(&self) -> Vec<&str> {
        let mut moves: Vec<&str> = self
            .steps
            .iter()
            .filter_map(|step| match step {
                Step::Generate(ask) => Some(&ask.moves),
                _ => None,
            })
            .flatten()
            .map(String::as_str)
            .collect();
        moves.sort_unstable();
        moves.dedup();
        moves
    }

    /// The signals its steps hand a model: clips of the project, by their
    /// ids, each once.
    pub fn signals(&self) -> Vec<&str> {
        let mut signals: Vec<&str> = self
            .steps
            .iter()
            .filter_map(|step| match step {
                Step::Generate(ask) => Some(&ask.signals),
                _ => None,
            })
            .flatten()
            .map(String::as_str)
            .collect();
        signals.sort_unstable();
        signals.dedup();
        signals
    }

    /// Whether the guide drawn of `sequence` is of only what a model films of it: every
    /// `render` step that draws it says `only=filmed`, and one draws it. What goes with
    /// such a guide, and what a take of it is held to, is read as the guide is drawn.
    pub fn only_filmed(&self, sequence: &str) -> bool {
        let mut drawn = self
            .steps
            .iter()
            .filter_map(|step| match step {
                Step::Render {
                    sequence: drawn,
                    only_filmed,
                    ..
                } if drawn == sequence => Some(*only_filmed),
                _ => None,
            })
            .peekable();
        drawn.peek().is_some() && drawn.all(|only| only)
    }

    /// The sequences its steps have Kerf draw.
    pub fn sequences(&self) -> impl Iterator<Item = &str> {
        self.steps.iter().filter_map(|step| match step {
            Step::Render { sequence, .. } => Some(sequence.as_str()),
            _ => None,
        })
    }

    /// Every file of the project it reads, as it names them: what a model is handed
    /// that no step made.
    pub fn reads(&self) -> Vec<&str> {
        let mut files: Vec<&str> = Vec::new();
        for step in &self.steps {
            if let Step::Generate(ask) = step {
                files.extend(ask.sources().filter_map(Source::file));
            }
        }
        files.sort_unstable();
        files.dedup();
        files
    }

    /// The files its steps make on the way, by the names they have in
    /// braces, the media's own left out.
    pub fn makes(&self) -> Vec<String> {
        let mut made: Vec<String> = self
            .steps
            .iter()
            .map(|step| step.makes().to_owned())
            .filter(|name| name != OUT)
            .collect();
        made.sort_unstable();
        made.dedup();
        made
    }

    /// The steps as roll `roll` of them is asked: each seed a `generate` step gives, that
    /// many on. A model that gives the same file for the same seed gives another for
    /// another roll, with nothing else of the shot changed.
    fn rolled(mut self, roll: u32) -> Self {
        for step in &mut self.steps {
            if let Step::Generate(ask) = step {
                ask.seed = ask.seed.map(|seed| seed.wrapping_add(u64::from(roll)));
            }
        }
        self
    }

    /// Steps' text with no comments and no spare space, which is what a take is held
    /// to: how it was typed is not the steps.
    pub fn essence(text: &str) -> String {
        text.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// What making a media runs and writes, for a person to see before it is
/// run.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// The take this making would be.
    pub take: u32,
    /// The take's file, which the run writes.
    pub file: PathBuf,
    /// The take's path as the document will have it.
    pub stored: String,
    /// Each step as a person reads it, in order.
    pub steps: Vec<String>,
    /// The steps, a line each.
    pub command: String,
    /// What is worth knowing before it is run, where a model has said what
    /// it takes and the recipe asks it for something else: a guide drawn at
    /// another size, a shot longer than it makes, a file it does not read.
    /// None of these stops a making.
    pub notes: Vec<String>,
    /// Which roll of the recipe this making is: how far on each seed is from the one its
    /// line gives. The recipe as it is written is roll 0.
    pub roll: u32,
    /// The media made.
    media: String,
    /// The steps as they were read for this plan, which is what runs.
    text: String,
}

/// `path`, which a project names, as a file inside `directory`: a recipe is
/// a command to run and a media's file is written over, so neither may be
/// somewhere else.
fn inside_project(directory: &Path, path: &str, what: &str) -> Result<PathBuf> {
    within(Path::new(""), path, what).map(|inside| directory.join(inside))
}

/// `path`, as a file in `folder` of a project names it, from the project's
/// folder: `../refs/boat.png` from `shots` is `refs/boat.png`. A path that
/// leaves the project is refused.
pub(crate) fn within(folder: &Path, path: &str, what: &str) -> Result<PathBuf> {
    let outside = || {
        EngineError::msg(format!(
            "the {what} `{path}` is not inside the project, so it is left alone"
        ))
    };
    let mut inside = PathBuf::new();
    for part in folder.components().chain(Path::new(path).components()) {
        match part {
            Component::Normal(name) => inside.push(name),
            Component::CurDir => {}
            Component::ParentDir if inside.pop() => {}
            _ => return Err(outside()),
        }
    }
    Ok(inside)
}

/// `directory` as a whole path, from the root.
fn rooted(directory: &Path) -> Result<PathBuf> {
    std::path::absolute(directory).map_err(|error| {
        EngineError::msg(format!(
            "cannot find the project {}: {error}",
            directory.display()
        ))
    })
}

/// A project's path with `/` between its parts, as documents write them.
pub(crate) fn stored(path: &Path) -> String {
    path.components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// The folder of the project a recipe is in, from the project's folder.
fn folder_of(recipe: &str) -> PathBuf {
    Path::new(recipe)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default()
}

/// The steps that make a media, read: their text, and what the text says, as its models
/// are asked.
pub(crate) struct Read {
    pub text: String,
    pub recipe: Recipe,
}

/// Read the steps that make media `id` of `project`. What the step that draws the media's
/// own file says is held to what that file is ([`kerf_model::making::check_out`]).
pub(crate) fn read(project: &kerf_model::Project, directory: &Path, id: &str) -> Result<Read> {
    let text = written(project, id)?;
    let recipe = Recipe::parse(&text)?;
    if let Some(media) = project.media(id) {
        kerf_model::making::check_out(&recipe.steps, &media.path).map_err(EngineError::msg)?;
    }
    let recipe = recipe.told(directory)?;
    Ok(Read { text, recipe })
}

/// What making media `id` of `project`, kept in `directory`, would run:
/// its steps read, and nothing run. Steps that could not run are
/// refused here, with why: a model that is not set up, a sequence the
/// project has not, a file they need that is not there.
pub fn plan(
    project: &kerf_model::Project,
    directory: &Path,
    id: &str,
    generator: &dyn Generator,
) -> Result<Plan> {
    plan_rolled(project, directory, id, generator, 0)
}

/// The roll a making of media `id` that is to be another of the same shot takes: one past
/// the last roll a take of its recipe, as the recipe is written now, was made with, and 0
/// where it has none.
pub fn next_roll(project: &kerf_model::Project, directory: &Path, id: &str) -> Result<u32> {
    let media = project
        .media(id)
        .ok_or_else(|| EngineError::NoMedia(id.to_string()))?;
    Ok(takes(project, directory, media)?
        .iter()
        .filter(|take| take.current)
        .map(|take| take.rolled + 1)
        .max()
        .unwrap_or(0))
}

/// [`plan`], of roll `roll` of the recipe: the same shot asked for with each seed its
/// lines give `roll` on, so that several takes of one recipe are not one picture.
pub fn plan_rolled(
    project: &kerf_model::Project,
    directory: &Path,
    id: &str,
    generator: &dyn Generator,
    roll: u32,
) -> Result<Plan> {
    // Each path a plan holds is whole: a step runs in the project's folder, where a path
    // from wherever this was asked does not lead.
    let directory = &rooted(directory)?;
    let Read { text, recipe } = read(project, directory, id)?;
    let recipe = recipe.rolled(roll);
    let media = project
        .media(id)
        .expect("`read` refuses an id that is no media of the project");
    for sequence in recipe.sequences() {
        if project.sequence(sequence).is_none() {
            return Err(EngineError::msg(format!(
                "the steps render sequence `{sequence}`, which this project has not"
            )));
        }
    }
    let made = recipe.makes();
    for file in recipe.reads() {
        let inside = within(Path::new(""), file, "file the making needs")?;
        if !directory.join(&inside).is_file() {
            // A file that is there, named so that it is not found.
            let why = if made.iter().any(|name| name == file) {
                format!(
                    ": `{file}` is a file a step makes, which a later step names in braces, `{{{file}}}`"
                )
            } else if stored(&inside) != file {
                format!(": it names `{file}`, and a file is named from the project's folder")
            } else {
                String::new()
            };
            return Err(EngineError::msg(format!(
                "the steps need `{}`, which is not there{why}",
                stored(&inside)
            )));
        }
    }
    for signal in recipe.signals() {
        Signal::read(project, signal).map_err(EngineError::msg)?;
    }
    for clip in recipe.moves() {
        Moves::sequence_of(project, clip).map_err(EngineError::msg)?;
    }
    // A guide of only what a model films, of a sequence none of whose clips one films, is
    // of nothing: said before anything is made, as drawing it would say.
    for step in &recipe.steps {
        if let Step::Render {
            sequence,
            only_filmed: true,
            ..
        } = step
            && project
                .sequence(sequence)
                .is_some_and(|drawn| !drawn.draws_filmed())
        {
            return Err(EngineError::msg(format!(
                "`only=filmed` draws the clips of sequence `{sequence}` a model films, and it has none: a clip that draws says so with `filmed=true`"
            )));
        }
    }
    let catalog = generator.catalog();
    for model in recipe.models() {
        catalog.find(model)?;
    }
    let place = takes::Place::of_media(directory, &media.path)?;
    let take = place.next();
    let working = place.working(take);
    let steps = recipe
        .steps
        .iter()
        .enumerate()
        .map(|(index, step)| match step {
            Step::Join { parts, to, lap } => format!(
                "Kerf joins {} end to end into {}{}",
                parts
                    .iter()
                    .map(|part| format!("{{{part}}}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                place.file_for(take, to).display(),
                match lap {
                    0 => String::new(),
                    1 => ", each part after the first without its first frame".to_owned(),
                    lap => format!(", each part after the first without its first {lap} frames"),
                }
            ),
            Step::Render {
                sequence,
                to,
                size,
                rate,
                pass,
                matte,
                only_filmed,
                from,
                seconds,
                policy,
            } => {
                let file = place.file_for(take, to);
                let packets = kerf_model::making::names_packets(to) || is_kpb2_path(&file);
                let what = match (pass, matte) {
                    (_, Some(clip)) => format!("the matte of `{clip}` in "),
                    (Pass::Picture, None) => String::new(),
                    (pass, None) => format!("the {} of ", pass.name()),
                };
                let what = match only_filmed {
                    true => format!("{what}what a model films of "),
                    false => what,
                };
                let mut at = Vec::new();
                if let Some((width, height)) = size {
                    at.push(format!("{width}x{height}"));
                }
                if let Some(rate) = rate {
                    at.push(format!("{rate} frames a second"));
                }
                let part = match (from, seconds) {
                    (None, None) => String::new(),
                    (from, Some(seconds)) => format!(
                        ", {} s of it from {} s",
                        plain(*seconds),
                        plain(from.unwrap_or(0.0))
                    ),
                    (Some(from), None) => format!(", from {} s on", plain(*from)),
                };
                let at = if at.is_empty() {
                    String::new()
                } else {
                    format!(" at {}", at.join(", "))
                };
                if packets {
                    let policy = policy.unwrap_or_default();
                    format!(
                        "Kerf packs {what}sequence {sequence}{part}{at} as Posterior v2 packets that ask a render model to {}{} to {}",
                        policy.mode.name(),
                        match policy.preserve {
                            Some(preserve) => format!(
                                ", held to every pixel known to a precision of {preserve} or better"
                            ),
                            None => String::new(),
                        },
                        file.display()
                    )
                } else {
                    format!(
                        "Kerf renders {what}sequence {sequence}{part}{at} to {}",
                        file.display()
                    )
                }
            }
            Step::Generate(ask) => {
                let reached = catalog
                    .find(&ask.model)
                    .expect("every model the steps ask for was looked up above");
                format!(
                    "{} is handed {} and asks model `{}` for {}",
                    reached.by,
                    request_file(&working, &recipe.steps, index).display(),
                    ask.model,
                    ask.shown()
                )
            }
        })
        .collect::<Vec<_>>();
    Ok(Plan {
        take,
        file: place.file(take),
        stored: place.stored(take),
        command: steps.join("\n"),
        steps,
        notes: notes(project, &recipe, catalog),
        roll,
        media: id.to_owned(),
        text,
    })
}

/// How a shot longer than a model makes at once is made, as a note says it.
const IN_PARTS: &str = "a longer shot is made in parts, each a guide of its part (`render <sequence> {b.mp4} from=<seconds> seconds=<seconds>`) and a `generate` that goes on from the part before (`first={a.mp4} from=<seconds>`), set end to end by `join {a.mp4} {b.mp4} {out} lap=1`";

/// A number as a line writes it: whole where it is, else to four places,
/// which holds 81 frames at 16 a second, 5.0625 s, as it is.
fn plain(number: f64) -> String {
    let text = format!("{number:.4}");
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

pub use kerf_model::making::guide_only_filmed;

/// What `recipe` asks of its models that they have said they do not take,
/// each as a line for whoever is about to make it, and what it hands one
/// that says nothing. A model that has not said what it takes
/// ([`model::ModelSpec`]) is asked nothing of here.
fn notes(project: &kerf_model::Project, recipe: &Recipe, catalog: &model::Catalog) -> Vec<String> {
    let mut notes = Vec::new();
    // A pass of how near things are, or which way they face, of a sequence with nothing in
    // depth is black on every frame: what a model is then handed tells it nothing.
    for step in &recipe.steps {
        let Step::Render {
            sequence,
            to,
            pass,
            only_filmed,
            ..
        } = step
        else {
            continue;
        };
        if !matches!(
            pass,
            Pass::Depth | Pass::Relative | Pass::Normals | Pass::Clay
        ) {
            continue;
        }
        let Some(drawn) = project.sequence(sequence) else {
            continue;
        };
        // As the step draws it: without what no model films, where it says so.
        let drawn = match only_filmed {
            true => std::borrow::Cow::Owned(drawn.only_filmed()),
            false => std::borrow::Cow::Borrowed(drawn),
        };
        let clips = || drawn.tracks.iter().flat_map(|track| &track.clips);
        if clips().any(kerf_model::Clip::in_depth) {
            continue;
        }
        // What the step draws of it, as the note says it.
        let its_clips = match only_filmed {
            true => "none of the clips of it a model films is in depth",
            false => "none of its clips is in depth",
        };
        let nested: Vec<&str> = clips()
            .filter_map(|clip| match &clip.content {
                kerf_model::Content::Sequence { sequence, .. } => Some(sequence.as_str()),
                _ => None,
            })
            .collect();
        notes.push(match nested.first() {
            Some(inner) => format!(
                "the {} of sequence `{sequence}` into `{{{to}}}` is black: {its_clips}, and a nested sequence is drawn flat, as one clip: render `{inner}` itself",
                pass.name()
            ),
            None => format!(
                "the {} of sequence `{sequence}` into `{{{to}}}` is black: {its_clips} (`three_d=true`, or a `gen=mesh` clip)",
                pass.name()
            ),
        });
    }
    for step in &recipe.steps {
        let Step::Generate(ask) = step else {
            continue;
        };
        // A signal that never changes says nothing of when, whatever the model.
        for signal in &ask.signals {
            if let Some(held) = Signal::read(project, signal)
                .ok()
                .and_then(|signal| signal.steady())
            {
                notes.push(format!(
                    "signal `{signal}` is {} on every frame, which says nothing of when: keyframe its `{value}`, as `set {signal} {value}={{0f:0 24f:1}}`",
                    plain(held),
                    value = kerf_model::SIGNAL_VALUE,
                ));
            }
        }
        let Some(takes) = catalog.spec(&ask.model) else {
            continue;
        };
        let model = &ask.model;
        // A guide Kerf draws, at another size or rate than the model reads it.
        let guide = ask.guide.as_ref().and_then(|guide| match guide.made() {
            Some(name) => recipe.steps.iter().find_map(|step| match step {
                Step::Render {
                    sequence,
                    to,
                    size,
                    rate,
                    from,
                    seconds,
                    ..
                } if to == name => Some((sequence, to, size, rate, from, seconds)),
                _ => None,
            }),
            None => None,
        });
        if let Some((sequence, to, size, rate, from, part)) = guide {
            // A guide longer than the model makes at once: what is past that is not read.
            if let (Some(most), Some(drawn)) = (takes.seconds, project.sequence(sequence)) {
                let long = part.unwrap_or(drawn.duration().seconds() - from.unwrap_or(0.0));
                if long > most + 1.0 / drawn.rate.fps().max(1.0) + 1e-6 {
                    notes.push(format!(
                        "the guide `{{{to}}}` is {} s and model `{model}` makes {} s at once, so the rest is left out: {IN_PARTS}",
                        plain(long),
                        plain(most)
                    ));
                }
            }
            let other_size = takes.size.is_some_and(|wanted| *size != Some(wanted));
            let other_rate = takes
                .rate
                .is_some_and(|wanted| rate.is_none_or(|rate| (rate.fps() - wanted).abs() > 1e-3));
            // Packets are packed at a scale of the sequence and its own rate, so no size or
            // rate of a model's is to be asked of them.
            if (other_size || other_rate) && !kerf_model::making::names_packets(to) {
                let mut line = format!("render {sequence} {{{to}}}");
                let mut what = Vec::new();
                if let Some((width, height)) = takes.size {
                    line.push_str(&format!(" size={width}x{height}"));
                    what.push(format!("{width}x{height}"));
                }
                if let Some(wanted) = takes.rate {
                    line.push_str(&format!(" rate={}", plain(wanted)));
                    what.push(format!("{} frames a second", plain(wanted)));
                }
                notes.push(format!(
                    "the guide `{{{to}}}` is not drawn as model `{model}` reads it, {}: `{line}` draws only what it reads, in less time",
                    what.join(" at ")
                ));
            }
            // A sequence of another shape than the picture the model makes loses its edges.
            let drawn = size.or(takes.size);
            if let (Some((width, height)), Some(sequence)) = (drawn, project.sequence(sequence)) {
                let (own, wanted) = (
                    f64::from(sequence.width) / f64::from(sequence.height.max(1)),
                    f64::from(width) / f64::from(height),
                );
                if (own / wanted - 1.0).abs() > 0.01 {
                    notes.push(format!(
                        "sequence `{}` is {}x{}, another shape than the {width}x{height} of its guide: the guide fills that size, and the {} of the sequence are cut off",
                        sequence.id,
                        sequence.width,
                        sequence.height,
                        if own > wanted { "sides" } else { "top and bottom" }
                    ));
                }
            }
        }
        if let (Some(asked), Some(most)) = (ask.seconds, takes.seconds)
            && asked > most + 1e-6
        {
            notes.push(format!(
                "`seconds={}` is more than model `{model}` makes at once, {} s: {IN_PARTS}",
                plain(asked),
                plain(most)
            ));
        }
        // Clips of the guide that say what they are, to a model that hears none of it.
        let unheard = takes
            .reads
            .as_ref()
            .filter(|reads| !reads.iter().any(|read| read == model::REGIONS));
        if let (
            Some(_),
            Some(Step::Render {
                sequence,
                only_filmed,
                ..
            }),
        ) = (unheard, regions::guide_drawn(&recipe.steps, ask))
        {
            let clips: Vec<String> = regions::said(project, sequence, *only_filmed)
                .into_iter()
                .flat_map(|region| region.clips)
                .map(|clip| format!("`{clip}`"))
                .collect();
            if !clips.is_empty() {
                notes.push(format!(
                    "model `{model}` is not told what a clip says it is (`prompt=` on {}): say it in the step's prompt",
                    clips.join(", ")
                ));
            }
        }
        if let Some(reads) = &takes.reads {
            let named: Vec<String> = ask
                .guides
                .iter()
                .map(|(name, _)| format!("guide_{name}"))
                .collect();
            let given = [
                ("guide", ask.guide.is_some()),
                ("first", ask.first.is_some()),
                ("last", ask.last.is_some()),
                ("ref", !ask.references.is_empty()),
                (model::SIGNAL, !ask.signals.is_empty()),
                (model::MOVES, !ask.moves.is_empty()),
            ]
            .into_iter()
            .chain(named.iter().map(|name| (name.as_str(), true)))
            .collect::<Vec<_>>();
            for (name, _) in given
                .iter()
                .filter(|(name, given)| *given && !reads.iter().any(|read| read == name))
            {
                notes.push(format!(
                    "model `{model}` has no use for `{name}=`: {}",
                    if reads.is_empty() {
                        "it takes a prompt alone".to_owned()
                    } else {
                        format!("of what a line hands it, it reads {}", reads.join(", "))
                    }
                ));
            }
        }
        if !takes.more.is_empty() {
            for name in ask
                .more
                .keys()
                .filter(|name| !takes.more.contains_key(*name))
            {
                notes.push(format!(
                    "model `{model}` has nothing named `{name}` to set: beside what every model is asked, a line sets its {}",
                    takes.more.keys().cloned().collect::<Vec<_>>().join(", ")
                ));
            }
        }
    }
    notes
}

/// What a making made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Made {
    /// The take it is.
    pub take: u32,
    /// The take's path as the document names it: what the media's line
    /// takes for the media to be this take.
    pub stored: String,
}

/// Run `plan`: each step of the recipe as it was read for the plan, in
/// order. Each line a program writes to stderr goes to `on_line`. The take
/// is there only when every step has ended well and the last has written
/// something: a failed run leaves no take, and the media as it was.
///
/// While it runs it says what it is doing where another program can see
/// it ([`mod@told`]), and stops when one asks it to ([`ask_to_stop`]).
pub fn make(
    project: &kerf_model::Project,
    directory: &Path,
    plan: &Plan,
    generator: &dyn Generator,
    cancellation: &CancellationToken,
    mut on_line: impl FnMut(&str),
) -> Result<Made> {
    let directory = &rooted(directory)?;
    let media = project
        .media(&plan.media)
        .ok_or_else(|| EngineError::NoMedia(plan.media.to_string()))?;
    let recipe = Recipe::parse(&plan.text)?
        .told(directory)?
        .rolled(plan.roll);
    let place = takes::Place::of_media(directory, &media.path)?;
    // What the take is made from, read before anything runs.
    let from = takes::from(project, directory, &plan.text, &recipe)?;
    for model in recipe.models() {
        generator.catalog().find(model)?;
    }
    // A take made since the plan was shown keeps its number.
    let take = place.next().max(plan.take);
    let working = place.working(take);
    let making = place.making(take);
    std::fs::create_dir_all(&working)?;
    // What an earlier run left must not pass for this one's. Most often there is none.
    if let Err(error) = std::fs::remove_file(&making)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        log::warn!(
            "what an earlier making left in {} could not be taken away: {error}",
            making.display()
        );
    }
    let making_it = Making {
        project,
        directory,
        place: &place,
        take,
        generator,
        cancellation,
    };
    let telling = told::Telling::begin(directory, &plan.media, take, cancellation);
    let made = (|| {
        let ran = making_it
            .run(&recipe, &mut |line| {
                telling.say(line);
                on_line(line);
            })
            .and_then(|()| match std::fs::metadata(&making) {
                Ok(metadata) if metadata.is_file() && metadata.len() > 0 => Ok(()),
                _ => Err(EngineError::msg(format!(
                    "the steps ended well and wrote nothing to {}",
                    making.display()
                ))),
            });
        if let Err(error) = ran {
            // Best effort: what is told is why the run failed, and a failed run is no take
            // whatever it left.
            let _ = std::fs::remove_file(&making);
            let _ = std::fs::remove_dir_all(&working);
            return Err(error);
        }
        std::fs::rename(&making, place.file(take))?;
        takes::record(&place, take, from, plan.roll)?;
        // What it was made from, to go back to: not what the take stands on, so one that
        // cannot be kept is still a take.
        let kept = takes::keep(&place, take, &plan.text, plan.roll);
        if let Err(error) = kept {
            log::warn!(
                "take {take} of `{}` is made, and what it was made from could not be kept with it: {error}",
                plan.media
            );
        }
        Ok(Made {
            take,
            stored: place.stored(take),
        })
    })();
    telling.end(made.as_ref().map(|made| made.take));
    made
}

/// One making under way: what it reads, where it runs, and what it writes.
struct Making<'a> {
    project: &'a kerf_model::Project,
    /// The project's folder, which a step runs in and names its files from.
    directory: &'a Path,
    place: &'a takes::Place,
    take: u32,
    generator: &'a dyn Generator,
    cancellation: &'a CancellationToken,
}

impl Making<'_> {
    /// Run `command` in the project's folder to its end; one that does not
    /// end well is an error with what it said.
    fn supervised(
        &self,
        mut command: Command,
        program: &str,
        on_line: &mut dyn FnMut(&str),
    ) -> Result<()> {
        command.current_dir(self.directory);
        let finished = sidecar::run(command, self.cancellation, on_line)?;
        if finished.status.success() {
            Ok(())
        } else {
            Err(EngineError::msg(format!(
                "{program} failed ({}): {}",
                finished.status,
                finished.stderr.trim()
            )))
        }
    }

    /// The file `{name}` stands for in this take's steps.
    fn file_for(&self, name: &str) -> PathBuf {
        self.place.file_for(self.take, name)
    }

    /// What the clips of the guide `ask` hands its model say they are ([`regions`]), each with
    /// a mask of where the guide shows them, drawn beside the step's `request` as the guide is
    /// drawn. None where the model has not said it reads them, or no step of `recipe` draws
    /// its guide.
    fn regions(
        &self,
        recipe: &Recipe,
        ask: &model::Ask,
        request: &Path,
        on_line: &mut dyn FnMut(&str),
    ) -> Result<Vec<model::Region>> {
        let reads = self
            .generator
            .catalog()
            .spec(&ask.model)
            .and_then(|takes| takes.reads.as_ref());
        if !reads.is_some_and(|reads| reads.iter().any(|read| read == model::REGIONS)) {
            return Ok(Vec::new());
        }
        let Some(Step::Render {
            sequence,
            size,
            rate,
            only_filmed,
            from,
            seconds,
            ..
        }) = regions::guide_drawn(&recipe.steps, ask)
        else {
            return Ok(Vec::new());
        };
        let said = regions::said(self.project, sequence, *only_filmed);
        if said.is_empty() {
            return Ok(Vec::new());
        }
        let catalog = kerf_model::Catalog::builtin_arc();
        let mut resolved = self.project.clone();
        resolved.resolve_paths(&catalog, self.directory);
        let range = part_of(&resolved, sequence, *from, *seconds)?;
        let folder = request.parent().unwrap_or(self.directory);
        let mut regions = Vec::new();
        for (index, region) in said.into_iter().enumerate() {
            let mask = folder.join(format!("region{}.mp4", index + 1));
            let clips = region.clips.join("`, `");
            render_program_with_cancellation(
                &resolved,
                Some(sequence),
                range,
                &RenderOptions {
                    output: mask.to_string_lossy().into_owned(),
                    project_dir: Some(self.directory.to_path_buf()),
                    catalog: Some(std::sync::Arc::clone(&catalog)),
                    size: *size,
                    rate: *rate,
                    matte: region.clips,
                    only_filmed: *only_filmed,
                    sound: false,
                    ..RenderOptions::default()
                },
                self.cancellation,
                Some(|done: f64| {
                    on_line(&format!("drawing where `{clips}` is: {:.0}%", done * 100.0));
                }),
            )?;
            regions.push(model::Region {
                prompt: region.prompt,
                mask: mask.to_string_lossy().into_owned(),
            });
        }
        Ok(regions)
    }

    /// Run each step of `recipe`, in order, stopping at the first that fails. A `render` step
    /// draws with those that follow it that are drawn with it ([`drawn_together`]).
    fn run(&self, recipe: &Recipe, on_line: &mut dyn FnMut(&str)) -> Result<()> {
        let mut drawn = vec![false; recipe.steps.len()];
        for (index, step) in recipe.steps.iter().enumerate() {
            match step {
                Step::Join { parts, to, lap } => {
                    on_line(&format!("joining {} parts", parts.len()));
                    let files: Vec<PathBuf> =
                        parts.iter().map(|part| self.file_for(part)).collect();
                    let to = self.file_for(to);
                    let lossless = match passes_joined(&recipe.steps[..index], parts) {
                        Some(greys) => Some(kerf_render::pass_codec(&to, greys)?),
                        None => None,
                    };
                    let command = join_command(&files, &to, *lap, lossless.as_ref());
                    self.supervised(command, "ffmpeg", &mut |_| {})?;
                }
                Step::Render { .. } if drawn[index] => {}
                Step::Render {
                    sequence,
                    to,
                    size,
                    rate,
                    only_filmed,
                    from,
                    seconds,
                    policy,
                    ..
                } => {
                    let catalog = kerf_model::Catalog::builtin_arc();
                    let target_path = self.file_for(to);
                    if kerf_model::making::names_packets(to) || is_kpb2_path(&target_path) {
                        if self.cancellation.is_cancelled() {
                            return Err(EngineError::Cancelled);
                        }
                        drawn[index] = true;
                        let mut resolved = self.project.clone();
                        resolved.resolve_paths(&catalog, self.directory);
                        let range = part_of(&resolved, sequence, *from, *seconds)?;
                        if *only_filmed
                            && let Some(seq_mut) = resolved
                                .sequences
                                .iter_mut()
                                .find(|s| s.id == sequence.as_str())
                        {
                            *seq_mut = seq_mut.only_filmed();
                        }
                        let options = packets_of(&resolved, sequence, *size, range, *policy)?;
                        on_line(&format!("packing {sequence}: 0%"));
                        let report =
                            kerf_render::kpb2::pack(&resolved, &catalog, &options, &target_path)
                                .map_err(EngineError::msg)?;
                        on_line(&format!(
                            "packing {sequence}: 100% ({} frames, {} tensors, {} bytes)",
                            report.frames,
                            report.tensors.len(),
                            report.bytes
                        ));
                    } else if is_kpb_path(&target_path) {
                        if self.cancellation.is_cancelled() {
                            return Err(EngineError::Cancelled);
                        }
                        drawn[index] = true;
                        let mut resolved = self.project.clone();
                        resolved.resolve_paths(&catalog, self.directory);
                        let range = part_of(&resolved, sequence, *from, *seconds)?;
                        if *only_filmed
                            && let Some(seq_mut) = resolved
                                .sequences
                                .iter_mut()
                                .find(|s| s.id == sequence.as_str())
                        {
                            *seq_mut = seq_mut.only_filmed();
                        }
                        let seq = kerf_model::program::program_sequence(&resolved, Some(sequence))?;
                        let out_size = size.unwrap_or((seq.width, seq.height));
                        let fps = rate
                            .map(|r| r.fps())
                            .unwrap_or_else(|| seq.rate.fps())
                            .round()
                            .clamp(1.0, 240.0) as u32;
                        let (start_at, span_secs) = match range {
                            Some((start, end)) => {
                                (start, (end.seconds() - start.seconds()).max(0.0))
                            }
                            None => (kerf_model::Time::ZERO, seq.duration().seconds().max(0.0)),
                        };
                        let frame_count = ((span_secs * f64::from(fps)).round() as usize).max(1);
                        const KPB_PASSES: &[(&str, Pass)] = &[
                            ("clay", Pass::Clay),
                            ("depth", Pass::Depth),
                            ("normals", Pass::Normals),
                            ("ids", Pass::Ids),
                            ("motion", Pass::Motion),
                        ];
                        let spec = kerf_render::still::MultipassBundleSpec {
                            sequence: Some(sequence),
                            passes: KPB_PASSES,
                            size: out_size,
                            fps,
                            frame_count,
                            still_at: None,
                            include_clean_bg: true,
                            clean_plate: true,
                            extra_passes: &[],
                        };
                        on_line(&format!("rendering {sequence}: 0%"));
                        let report = if start_at == kerf_model::Time::ZERO {
                            kerf_render::still::write_multipass_bundle_with_catalog(
                                &resolved,
                                &catalog,
                                &spec,
                                &target_path,
                            )?
                        } else {
                            kerf_render::still::write_multipass_bundle_from_with_catalog(
                                &resolved,
                                &catalog,
                                &spec,
                                start_at,
                                &target_path,
                            )?
                        };
                        on_line(&format!(
                            "rendering {sequence}: 100% ({} frames, {} passes, {} bytes)",
                            report.frames,
                            report.passes.len(),
                            report.bytes
                        ));
                    } else {
                        let together = drawn_together(&recipe.steps, index);
                        let opts = together
                            .iter()
                            .filter_map(|at| {
                                let Step::Render {
                                    to, pass, matte, ..
                                } = &recipe.steps[*at]
                                else {
                                    unreachable!("only render steps are drawn together");
                                };
                                let path = self.file_for(to);
                                if is_kpb_path(&path)
                                    || is_kpb2_path(&path)
                                    || kerf_model::making::names_packets(to)
                                {
                                    return None;
                                }
                                drawn[*at] = true;
                                Some(RenderOptions {
                                    output: path.to_string_lossy().into_owned(),
                                    project_dir: Some(self.directory.to_path_buf()),
                                    catalog: Some(std::sync::Arc::clone(&catalog)),
                                    size: *size,
                                    rate: *rate,
                                    pass: *pass,
                                    matte: matte.iter().cloned().collect(),
                                    only_filmed: *only_filmed,
                                    // What a step makes is for a model to follow, or a shot of its
                                    // own: a picture, with no sound.
                                    sound: false,
                                    ..RenderOptions::default()
                                })
                            })
                            .collect::<Vec<_>>();
                        let mut resolved = self.project.clone();
                        resolved.resolve_paths(&catalog, self.directory);
                        let range = part_of(&resolved, sequence, *from, *seconds)?;
                        render_passes_with_cancellation(
                            &resolved,
                            Some(sequence),
                            range,
                            &opts,
                            self.cancellation,
                            Some(|done: f64| {
                                on_line(&format!("rendering {sequence}: {:.0}%", done * 100.0));
                            }),
                        )?;
                    }
                }
                Step::Generate(ask) => {
                    let request =
                        request_file(&self.place.working(self.take), &recipe.steps, index);
                    if let Some(folder) = request.parent() {
                        std::fs::create_dir_all(folder)?;
                    }
                    let signals = ask
                        .signals
                        .iter()
                        .map(|signal| Signal::read(self.project, signal))
                        .collect::<std::result::Result<Vec<_>, _>>()
                        .map_err(EngineError::msg)?;
                    let moves = if ask.moves.is_empty() {
                        Vec::new()
                    } else {
                        // Where a clip is is read from the frame, which wants its media.
                        let catalog = kerf_model::Catalog::builtin();
                        let mut resolved = self.project.clone();
                        resolved.resolve_paths(catalog, self.directory);
                        on_line("reading where what moves goes");
                        ask.moves
                            .iter()
                            .map(|clip| {
                                // As the guide shows it, where that is of only what a
                                // model films.
                                let only_filmed = Moves::sequence_of(&resolved, clip)
                                    .is_ok_and(|sequence| recipe.only_filmed(&sequence));
                                Moves::read_with_catalog(&resolved, catalog, clip, only_filmed)
                            })
                            .collect::<std::result::Result<Vec<_>, _>>()
                            .map_err(EngineError::msg)?
                    };
                    let regions = self.regions(recipe, ask, &request, on_line)?;
                    let mut asked = model::request(
                        ask,
                        &|file| {
                            within(Path::new(""), file, "file the making needs")
                                .map(|inside| self.directory.join(inside))
                        },
                        &|name| self.file_for(name),
                        &signals,
                        &moves,
                        regions,
                    )?;
                    // Extract still frames for video inputs:
                    // - Explicit frame anchors (`@first`, `@0f`, `@1.5s`, `@last`) on `first`,
                    //   `last`, or `ref` extract that exact frame.
                    // - Without an anchor, a video given as `first=` takes its last frame (shot
                    //   continuation) and as `last=` takes its first frame (leading into a shot).
                    let working = self.place.working(self.take);
                    let mut extract_frame = |slot: &mut Option<String>,
                                             anchor: Option<kerf_model::making::FrameAnchor>,
                                             default_last: bool|
                     -> Result<()> {
                        let Some(file) = slot.as_deref().map(PathBuf::from) else {
                            return Ok(());
                        };
                        let resolved_anchor = match anchor {
                            Some(explicit) => explicit,
                            None if in_motion(&file) => {
                                if default_last {
                                    kerf_model::making::FrameAnchor::Last
                                } else {
                                    kerf_model::making::FrameAnchor::First
                                }
                            }
                            None => return Ok(()),
                        };
                        let tag = resolved_anchor.shown().replace('.', "_");
                        let still = working.join(format!(
                            "{}.{tag}.png",
                            file.file_stem().unwrap_or_default().to_string_lossy()
                        ));
                        on_line(&format!(
                            "taking frame {} of {}",
                            resolved_anchor.shown(),
                            file.file_name().unwrap_or_default().to_string_lossy()
                        ));
                        self.supervised(
                            still_command_at(&file, &still, resolved_anchor),
                            "ffmpeg",
                            &mut |_| {},
                        )?;
                        *slot = Some(still.to_string_lossy().into_owned());
                        Ok(())
                    };
                    extract_frame(
                        &mut asked.first,
                        ask.first.as_ref().and_then(Source::anchor),
                        true,
                    )?;
                    extract_frame(
                        &mut asked.last,
                        ask.last.as_ref().and_then(Source::anchor),
                        false,
                    )?;
                    for (idx, (ref_path, ref_src)) in
                        asked.references.iter_mut().zip(&ask.references).enumerate()
                    {
                        if let Some(anchor) = ref_src.anchor() {
                            let file = PathBuf::from(&*ref_path);
                            let tag = anchor.shown().replace('.', "_");
                            let still = working.join(format!(
                                "{}.ref{idx}.{tag}.png",
                                file.file_stem().unwrap_or_default().to_string_lossy()
                            ));
                            on_line(&format!(
                                "taking reference frame {} of {}",
                                anchor.shown(),
                                file.file_name().unwrap_or_default().to_string_lossy()
                            ));
                            self.supervised(
                                still_command_at(&file, &still, anchor),
                                "ffmpeg",
                                &mut |_| {},
                            )?;
                            *ref_path = still.to_string_lossy().into_owned();
                        }
                    }
                    std::fs::write(&request, asked.file()?)?;
                    self.generator.generate(
                        &Generation {
                            request: &asked,
                            file: &request,
                            directory: self.directory,
                            cancellation: self.cancellation,
                        },
                        on_line,
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// Where the request of step `index` of `steps` is written, in a take's `working` folder,
/// with what its model's program keeps beside it: the guide and the graph as they went up.
/// A take one model makes has them in the folder itself. One that several make, a still and
/// then the shot of it, a matte and then a plate, the parts of a longer shot, has each
/// step's in a folder of the step's number (`step2/request.json`), where they were all
/// written to the one name and only the last step's were left to read.
fn request_file(working: &Path, steps: &[Step], index: usize) -> PathBuf {
    let asked = steps
        .iter()
        .filter(|step| matches!(step, Step::Generate(_)))
        .count();
    if asked > 1 {
        working
            .join(format!("step{}", index + 1))
            .join(model::REQUEST_FILE)
    } else {
        working.join(model::REQUEST_FILE)
    }
}

/// What a `render` step into a `.kpb2` file packs: the frames of `range` of `sequence` (all
/// of them when none) as Posterior v2 packets that ask `policy` of a render model, at the
/// share of the sequence's size that `size` is. A size that is no one share of it, from 1/16
/// to 1, is refused: packets are the sequence's own frames, never stretched.
fn packets_of(
    project: &kerf_model::Project,
    sequence: &str,
    size: Option<(u32, u32)>,
    range: Option<(kerf_model::Time, kerf_model::Time)>,
    policy: Option<kerf_model::making::Policy>,
) -> Result<kerf_render::kpb2::PackOptions> {
    let drawn = project
        .sequence(sequence)
        .ok_or_else(|| EngineError::msg(format!("no sequence `{sequence}`")))?;
    let scale = match size {
        None => 1.0,
        Some((width, height)) => {
            let scale = f64::from(height) / f64::from(drawn.height);
            let side = |side: u32| ((f64::from(side) * scale).round() as u32).max(1);
            if !(1.0 / 16.0..=1.0).contains(&scale)
                || (side(drawn.width), side(drawn.height)) != (width, height)
            {
                return Err(EngineError::msg(format!(
                    "`render {sequence} … size={width}x{height}` is not sequence `{sequence}`'s {}x{} at one scale from 1/16 to 1, which Posterior v2 packets are drawn at: half of it is `size={}x{}`",
                    drawn.width,
                    drawn.height,
                    drawn.width.div_ceil(2),
                    drawn.height.div_ceil(2)
                )));
            }
            scale
        }
    };
    let policy = policy.unwrap_or_default();
    Ok(kerf_render::kpb2::PackOptions {
        packets: kerf_render::kpb2::PacketOptions {
            sequence: Some(sequence.to_owned()),
            scale,
            policy: kerf_generate_api::posterior::PosteriorPolicy {
                mode: match policy.mode {
                    kerf_model::making::PolicyMode::Forward => {
                        kerf_generate_api::posterior::Mode::Forward
                    }
                    kerf_model::making::PolicyMode::Inverse => {
                        kerf_generate_api::posterior::Mode::Inverse
                    }
                    kerf_model::making::PolicyMode::Relight => {
                        kerf_generate_api::posterior::Mode::Relight
                    }
                    kerf_model::making::PolicyMode::Harmonize => {
                        kerf_generate_api::posterior::Mode::Harmonize
                    }
                    kerf_model::making::PolicyMode::Complete => {
                        kerf_generate_api::posterior::Mode::Complete
                    }
                    kerf_model::making::PolicyMode::Compose4d => {
                        kerf_generate_api::posterior::Mode::Compose4d
                    }
                },
                preserve_observed_min_precision: policy.preserve,
                ..kerf_generate_api::posterior::PosteriorPolicy::default()
            },
            ..kerf_render::kpb2::PacketOptions::default()
        },
        frames: range.map(|(start, end)| {
            let first = drawn.rate.frames_floor(start);
            first..drawn.rate.frames_floor(end).max(first + 1)
        }),
        holdout: None,
        target: None,
    })
}

/// Whether `file` is named as a lossless Kerf Pass Bundle (`.kpb`, case-insensitive).
fn is_kpb_path(file: &Path) -> bool {
    file.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("kpb"))
}

/// Whether `file` is named as Posterior v2 packets (`.kpb2`, case-insensitive): what the
/// media's own file is where its path is, whatever `{out}` says in braces.
fn is_kpb2_path(file: &Path) -> bool {
    file.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("kpb2"))
}

/// Whether `file` is named as a picture in motion is.
pub(crate) fn in_motion(file: &Path) -> bool {
    file.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            ["mp4", "mov", "mkv", "webm", "m4v"]
                .iter()
                .any(|known| extension.eq_ignore_ascii_case(known))
        })
}

/// The command that writes a single anchored frame of `file` to `still`.
fn still_command_at(file: &Path, still: &Path, anchor: kerf_model::making::FrameAnchor) -> Command {
    use kerf_model::making::FrameAnchor;
    let mut command = kerf_media::process::ffmpeg::hidden_command(
        kerf_media::process::ffmpeg::resolve_ffmpeg_bin(),
    );
    command.args(["-hide_banner", "-loglevel", "error", "-y"]);
    match anchor {
        FrameAnchor::First | FrameAnchor::Frame(0) => {
            command.arg("-i").arg(file).args(["-frames:v", "1"]);
        }
        FrameAnchor::Last => {
            // The last second of it, each frame written over the one before: what is left is the last.
            command
                .args(["-sseof", "-1"])
                .arg("-i")
                .arg(file)
                .args(["-update", "1"]);
        }
        FrameAnchor::Frame(n) => {
            command.arg("-i").arg(file).args([
                "-vf",
                &format!("select=eq(n\\,{n})"),
                "-fps_mode",
                "vfr",
                "-frames:v",
                "1",
            ]);
        }
        FrameAnchor::Time(t) => {
            command
                .args(["-ss", &format!("{:.6}", t.seconds())])
                .arg("-i")
                .arg(file)
                .args(["-frames:v", "1"]);
        }
    }
    command.arg(still);
    command
}

/// The `render` steps of `steps` drawn with the one at `index`, itself first: those of the steps
/// that follow it with no other kind between that draw the same part of the same sequence, at
/// the same size and rate and of the same clips, each a pass of what the others draw, which the
/// passes then share ([`kerf_compose::Compositor::passes`]). A step whose file another of those
/// steps writes too is drawn alone, where it comes, so that each file is what the last step to
/// write it made.
fn drawn_together(steps: &[Step], index: usize) -> Vec<usize> {
    let drawn = |step: &Step| match step {
        Step::Render {
            sequence,
            size,
            rate,
            only_filmed,
            from,
            seconds,
            ..
        } => Some((
            sequence.clone(),
            *size,
            *rate,
            *only_filmed,
            from.map(f64::to_bits),
            seconds.map(f64::to_bits),
        )),
        _ => None,
    };
    let run = &steps[index..];
    let run = &run[..run
        .iter()
        .position(|step| drawn(step).is_none())
        .unwrap_or(run.len())];
    let alone = |at: usize| {
        let writes = run[at].makes();
        run.iter()
            .enumerate()
            .any(|(other, step)| other != at && step.makes() == writes)
    };
    if alone(0) {
        return vec![index];
    }
    let first = drawn(&run[0]);
    (0..run.len())
        .filter(|at| drawn(&run[*at]) == first && !alone(*at))
        .map(|at| index + at)
        .collect()
}

/// Whether each of `parts` is a pass that one of `before` renders, and all of one kind: then
/// whether they are of greys ([`kerf_render::pass_of_greys`]). Passes are joined as they were
/// written, with no loss.
fn passes_joined(before: &[Step], parts: &[String]) -> Option<bool> {
    let kind = |part: &String| match before.iter().rev().find(|step| step.makes() == part)? {
        Step::Render { pass, matte, .. } if *pass != Pass::Picture || matte.is_some() => {
            Some(kerf_render::pass_of_greys(*pass, matte.is_some()))
        }
        _ => None,
    };
    let mut kinds = parts.iter().map(kind);
    let first = kinds.next()??;
    kinds.all(|kind| kind == Some(first)).then_some(first)
}

/// The command that sets `parts` end to end into `to`, each after the first without its
/// first `lap` frames, as a picture with no sound: in H.264 at a high quality, or with no loss
/// as `lossless` says, for passes.
fn join_command(
    parts: &[PathBuf],
    to: &Path,
    lap: u32,
    lossless: Option<&kerf_render::PassCodec>,
) -> Command {
    let mut command = kerf_media::process::ffmpeg::hidden_command(
        kerf_media::process::ffmpeg::resolve_ffmpeg_bin(),
    );
    command.args(["-hide_banner", "-loglevel", "error", "-y"]);
    for part in parts {
        command.arg("-i").arg(part);
    }
    let mut filter = String::new();
    let mut joined = String::new();
    for index in 0..parts.len() {
        if index > 0 && lap > 0 {
            filter.push_str(&format!(
                "[{index}:v]trim=start_frame={lap},setpts=PTS-STARTPTS[p{index}];"
            ));
            joined.push_str(&format!("[p{index}]"));
        } else {
            joined.push_str(&format!("[{index}:v]"));
        }
    }
    filter.push_str(&format!("{joined}concat=n={}:v=1:a=0[v]", parts.len()));
    command.args(["-filter_complex", &filter, "-map", "[v]", "-an"]);
    match lossless {
        Some(codec) => {
            command
                .args(&codec.video)
                .args(["-pix_fmt", codec.pix_fmt, "-f", codec.format])
        }
        None => {
            let video_args = kerf_render::encoder::software_encode_args(
                kerf_render::resolved_software_encoder(kerf_render::encoder::VideoCodec::H264),
                14,
                "medium",
            );
            command
                .args(&video_args)
                .args(["-pix_fmt", "yuv420p", "-f", "mp4"])
        }
    };
    command.arg(to);
    command
}

/// The part of `sequence` a `render` step draws: none for the whole of it.
fn part_of(
    project: &kerf_model::Project,
    sequence: &str,
    from: Option<f64>,
    seconds: Option<f64>,
) -> Result<Option<(kerf_model::Time, kerf_model::Time)>> {
    if from.is_none() && seconds.is_none() {
        return Ok(None);
    }
    let drawn = project
        .sequence(sequence)
        .ok_or_else(|| EngineError::msg(format!("no sequence `{sequence}`")))?;
    let ends = drawn.duration();
    let time = |seconds: f64| {
        kerf_model::Time::from_seconds(seconds)
            .ok_or_else(|| EngineError::msg(format!("{seconds} s is not a time")))
    };
    let start = time(from.unwrap_or(0.0))?;
    if start >= ends {
        return Err(EngineError::msg(format!(
            "`render {sequence} … from={}` starts where the sequence ends, at {} s",
            plain(from.unwrap_or(0.0)),
            plain(ends.seconds())
        )));
    }
    let end = match seconds {
        Some(seconds) => time(from.unwrap_or(0.0) + seconds)?.min(ends),
        None => ends,
    };
    Ok(Some((start, end)))
}

/// A line's words: split at spaces, with `"…"` keeping what it holds as
/// one word, `\"` and `\\` inside it standing for themselves. A recipe's lines are read so, and
/// those of the other text files a project keeps beside its document.
pub fn words(line: &str) -> std::result::Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut started = false;
    let mut characters = line.chars();
    while let Some(character) = characters.next() {
        match character {
            '"' => {
                started = true;
                loop {
                    match characters.next() {
                        Some('"') => break,
                        Some('\\') => match characters.next() {
                            Some(escaped @ ('"' | '\\')) => word.push(escaped),
                            Some(other) => {
                                word.push('\\');
                                word.push(other);
                            }
                            None => return Err("a quote is not closed".to_owned()),
                        },
                        Some(other) => word.push(other),
                        None => return Err("a quote is not closed".to_owned()),
                    }
                }
            }
            space if space.is_whitespace() => {
                if started {
                    words.push(std::mem::take(&mut word));
                    started = false;
                }
            }
            other => {
                started = true;
                word.push(other);
            }
        }
    }
    if started {
        words.push(word);
    }
    Ok(words)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod kpb_tests {
    use super::model::{Catalog as ModelCatalog, CatalogModel, Generation, Generator};
    use super::*;

    struct CopyGuideGenerator {
        catalog: ModelCatalog,
    }

    impl CopyGuideGenerator {
        fn new() -> Self {
            Self {
                catalog: ModelCatalog {
                    models: vec![CatalogModel {
                        provider: "stub".to_owned(),
                        name: "stub".to_owned(),
                        spec: None,
                        by: "kpb test".to_owned(),
                    }],
                    ..ModelCatalog::default()
                },
            }
        }
    }

    impl Generator for CopyGuideGenerator {
        fn catalog(&self) -> &ModelCatalog {
            &self.catalog
        }

        fn generate(
            &self,
            generation: &Generation,
            _: &mut dyn FnMut(&str),
        ) -> crate::model::HostResult<()> {
            let guide = generation.request.guide.as_deref().ok_or_else(|| {
                crate::model::GenerateError::msg("expected guide path in request")
            })?;
            std::fs::copy(guide, &generation.request.out)?;
            Ok(())
        }
    }

    #[test]
    fn render_step_targeting_kpb_emits_valid_lossless_kpb1_bundle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let directory = dir.path();

        // 1. Intermediate `render s1 {passes.kpb}` step feeding a `generate` step.
        let doc = concat!(
            "kerf 1\n",
            "project name=\"kpb_recipe\"\n",
            "media m1 path=\"shots/rendered.kpb\" rate=16 dur=8f video=160x96\n",
            "  render s1 {passes.kpb} size=160x96 rate=16\n",
            "  generate model=stub prompt=\"test\" guide={passes.kpb}\n",
            "sequence s1 rate=16 size=320x192 audio=48000\n",
            "  track V1 video\n",
            "    clip bg_shell gen=mesh@1 at=0f dur=8f\n",
            "      set kind=box height=4.0 z=2.0\n",
            "  track V2 video\n",
            "    clip fg_0 gen=mesh@1 at=0f dur=8f\n",
            "      set kind=box height=0.6 x={0f:-0.15 7f:0.15} y=0 z=2.0 rotate_y=25\n",
        );
        let project = kerf_lang::parse_document(doc, kerf_model::Catalog::builtin())
            .expect("valid recipe doc")
            .project;
        let generator = CopyGuideGenerator::new();
        let token = CancellationToken::new();
        let p = plan(&project, directory, "m1", &generator).expect("plan succeeds");
        let mut lines = Vec::new();
        let made = make(&project, directory, &p, &generator, &token, |line| {
            lines.push(line.to_owned());
        })
        .expect("make succeeds without FFmpeg");

        assert_eq!(made.take, 1);
        let work_kpb = directory.join("shots/rendered.takes/001.work/passes.kpb");
        assert!(work_kpb.is_file(), "working passes.kpb must exist");
        let raw = std::fs::read(&work_kpb).expect("read passes.kpb");
        assert!(
            raw.starts_with(b"KPB1"),
            "output must start with KPB1 magic"
        );

        let bundle = kerf_render::still::read_multipass_bundle(&work_kpb)
            .expect("passes.kpb must decode as valid KPB1 bundle");
        assert_eq!(
            (bundle.width, bundle.height, bundle.frames, bundle.fps),
            (160, 96, 8, 16)
        );
        let names: Vec<&str> = bundle.passes.iter().map(|p| p.name.as_str()).collect();
        for required in ["clay", "depth", "normals", "ids", "motion", "bg"] {
            assert!(
                names.contains(&required),
                "KPB1 bundle missing pass `{required}`: {names:?}"
            );
        }
        let depth = bundle.passes.iter().find(|p| p.name == "depth").unwrap();
        assert_eq!((depth.channels, depth.bytes_per_channel), (1, 2));

        // Take record & freshness caching must work cleanly on the produced take.
        let mut updated_proj = project.clone();
        updated_proj.media[0].path = made.stored.clone();
        let recorded =
            takes(&updated_proj, directory, updated_proj.media("m1").unwrap()).expect("takes");
        assert_eq!(recorded.len(), 1);
        assert!(recorded[0].chosen && recorded[0].changed.is_empty());

        // 2. Direct `render s1 {out}` with uppercase `.KPB` extension + `from`/`seconds` sub-range.
        let doc_sub = concat!(
            "kerf 1\n",
            "project name=\"kpb_subrange\"\n",
            "media m2 path=\"shots/sub.KPB\" rate=16 dur=4f video=128x64\n",
            "  render s1 {out} size=128x64 rate=16 from=0.25 seconds=0.25\n",
            "sequence s1 rate=16 size=320x192 audio=48000\n",
            "  track V1 video\n",
            "    clip fg_0 gen=mesh@1 at=0f dur=8f\n",
            "      set kind=box height=0.6 x={0f:-0.2 7f:0.2} y=0 z=2.0\n",
        );
        let proj_sub = kerf_lang::parse_document(doc_sub, kerf_model::Catalog::builtin())
            .expect("valid subrange kpb doc")
            .project;
        let p2 = plan(&proj_sub, directory, "m2", &generator).expect("plan m2");
        let made2 = make(&proj_sub, directory, &p2, &generator, &token, |_| {})
            .expect("make direct .KPB subrange");
        let out_kpb = directory.join(&made2.stored);
        let sub_bundle = kerf_render::still::read_multipass_bundle(&out_kpb)
            .expect("direct .KPB bundle decodes");
        assert_eq!(
            (
                sub_bundle.width,
                sub_bundle.height,
                sub_bundle.frames,
                sub_bundle.fps
            ),
            (128, 64, 4, 16)
        );
    }

    /// A `render` step into a `.kpb2` file packs the part of the sequence it names as Posterior
    /// v2 packets, at the scale its size is of the sequence's, each asking the policy the step
    /// says; and a size that is no scale of the sequence's is refused.
    #[test]
    fn render_step_into_kpb2_packs_posterior_packets_that_ask_its_policy() {
        use kerf_generate_api::kpb2::{Container, Kind, Kpb2Manifest};
        use kerf_generate_api::posterior::Mode;

        let dir = tempfile::tempdir().expect("tempdir");
        let directory = dir.path();
        let doc = |size: &str| {
            format!(
                concat!(
                    "kerf 1\n",
                    "project name=\"kpb2_recipe\"\n",
                    "media m1 path=\"shots/packets.bin\" rate=16 dur=8f video=160x96\n",
                    "  render s1 {{packets.kpb2}} policy=complete preserve=0.5 size={size} from=0.25 seconds=0.25\n",
                    "  generate model=stub prompt=\"test\" guide={{packets.kpb2}}\n",
                    "sequence s1 rate=16 size=320x192 audio=48000\n",
                    "  track V1 video\n",
                    "    clip fg_0 gen=mesh@1 at=0f dur=8f\n",
                    "      set kind=box height=0.6 x={{0f:-0.15 7f:0.15}} y=0 z=2.0 rotate_y=25\n",
                ),
                size = size
            )
        };
        let read = |size: &str| {
            kerf_lang::parse_document(&doc(size), kerf_model::Catalog::builtin())
                .expect("valid recipe doc")
                .project
        };
        let generator = CopyGuideGenerator::new();
        let token = CancellationToken::new();
        let project = read("160x96");
        let p = plan(&project, directory, "m1", &generator).expect("plan succeeds");
        assert!(
            p.steps[0].contains(
                "as Posterior v2 packets that ask a render model to complete, held to every pixel known to a precision of 0.5 or better"
            ),
            "{:?}",
            p.steps
        );
        let made =
            make(&project, directory, &p, &generator, &token, |_| {}).expect("make succeeds");
        // The stub model hands back its guide: the media's file is the packets.
        let bytes = std::fs::read(directory.join(&made.stored)).expect("read the packets");
        let file = Container::parse(&bytes, Kind::File).expect("a .kpb2 file");
        file.verify_hashes().expect("whole tensors");
        let manifest: Kpb2Manifest = file.manifest_as().expect("a manifest");
        assert_eq!((manifest.frames, manifest.size), (4, [160, 96]));
        assert_eq!(manifest.stream_c.len(), 4);
        for frame in &manifest.stream_c {
            assert_eq!(frame.policy.mode, Mode::Complete);
            assert_eq!(frame.policy.preserve_observed_min_precision, Some(0.5));
        }

        let stretched = read("160x120");
        let p = plan(&stretched, directory, "m1", &generator).expect("plan succeeds");
        let refused = make(&stretched, directory, &p, &generator, &token, |_| {})
            .expect_err("a size that is no scale of the sequence's");
        assert!(
            refused
                .to_string()
                .contains("is not sequence `s1`'s 320x192 at one scale from 1/16 to 1"),
            "{refused}"
        );

        // The media's own file named `.kpb2` is packets too, whatever `{out}` says in
        // braces: the same step into it packs the bytes the step into `{packets.kpb2}` did.
        let own = |path: &str, more: &str| {
            let generate = "  generate model=stub prompt=\"test\" guide={packets.kpb2}\n";
            doc("160x96")
                .replace("shots/packets.bin", path)
                .replace("{packets.kpb2} policy=complete", "{out} policy=complete")
                .replace(" seconds=0.25\n", &format!(" seconds=0.25{more}\n"))
                .replace(generate, "")
        };
        let planned = |text: &str| {
            let project = kerf_lang::parse_document(text, kerf_model::Catalog::builtin())
                .map_err(|refused| refused[0].message.clone())?
                .project;
            let p = plan(&project, directory, "m1", &generator).map_err(|e| e.to_string())?;
            Ok::<_, String>((project, p))
        };
        let (project, p) = planned(&own("shots/own.KPB2", "")).expect("plan succeeds");
        assert!(
            p.steps[0].contains("as Posterior v2 packets that ask a render model to complete"),
            "{:?}",
            p.steps
        );
        let own_made =
            make(&project, directory, &p, &generator, &token, |_| {}).expect("make succeeds");
        let own_bytes = std::fs::read(directory.join(&own_made.stored)).expect("read the packets");
        assert!(
            own_bytes == bytes,
            "`{{out}}` packs what `{{packets.kpb2}}` does"
        );
        // And each is still held to what its file is.
        for (path, more, why) in [
            ("shots/own.mp4", "", "which is not packets"),
            (
                "shots/own.kpb2",
                " pass=depth",
                "`pass=` is not of Posterior v2 packets",
            ),
            (
                "shots/own.kpb2",
                " rate=16",
                "`rate=` is not of Posterior v2 packets",
            ),
        ] {
            let refused = planned(&own(path, more)).map(|_| ()).expect_err(why);
            assert!(refused.contains(why), "{refused}");
        }
    }

    /// A `.kpb2` file a step reads is a picture in motion once a render model has answered
    /// it, and until then a file of what a model is sent.
    #[test]
    fn a_kpb2_file_a_step_reads_is_a_picture_once_a_model_answered_it() {
        use kerf_generate_api::kpb2::{encode, Data, Kind, TensorOut};
        use kerf_generate_api::posterior::{Continuity, Dtype};

        let dir = tempfile::tempdir().expect("tempdir");
        let directory = dir.path();
        for (name, tensor) in [
            ("made.kpb2", "hdr_linear_rgb"),
            ("sent.kpb2", "direct_radiance"),
        ] {
            let said = serde_json::json!({
                "frames": 1,
                "size": [2, 1],
                "stream_c": [{"clock": {"dt_flicks": 29_400_000}}],
            });
            let serde_json::Value::Object(said) = said else {
                panic!("an object");
            };
            let tensors = [TensorOut {
                name: tensor,
                dtype: Dtype::F16,
                shape: [1, 1, 2, 3],
                data: Data::Inline(&[0; 12]),
            }];
            let file = encode(Kind::File, 0, Continuity::Continuous, said, &tensors, true);
            std::fs::write(directory.join(name), file.expect("a file")).expect("written");
        }
        let text = concat!(
            "kerf 1\nproject name=\"t\"\n",
            "media m1 path=\"shots/take.mp4\" rate=16 dur=8f video=160x96\n",
            "  generate model=stub prompt=\"test\" guide=made.kpb2 ref=sent.kpb2\n",
            "sequence s1 rate=16 size=320x192 audio=48000\n",
        );
        let project = kerf_lang::parse_document(text, kerf_model::Catalog::builtin())
            .expect("a document")
            .project;
        let drawn = graph(&project, directory, "m1", &CopyGuideGenerator::new()).expect("a graph");
        assert_eq!(drawn.error, None);
        for (file, gives) in [
            ("file:made.kpb2", graph::Gives::Video),
            ("file:sent.kpb2", graph::Gives::File),
        ] {
            let node = drawn.nodes.iter().find(|node| node.id == file);
            assert_eq!(node.map(|node| node.gives), Some(gives), "{file}");
            let edge = drawn.edges.iter().find(|edge| edge.from == file);
            assert_eq!(edge.map(|edge| edge.gives), Some(gives), "{file}");
        }
    }
}
