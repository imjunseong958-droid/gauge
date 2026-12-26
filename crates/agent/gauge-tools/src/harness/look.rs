//! `look`: which reading its arguments ask for, refused where they do not go together, and
//! what it reads beside the project: the catalog's effects and clip properties, and fonts.

use super::tools::{
    input, strip_top_level_nulls, CutsWith, EyeWith, FlickerWith, GeoSpreadsheetWith, LookInput,
    PickInput, Toggle,
};
use super::{program, program_position, MAX_LOOK_FRAMES, MAX_SHEET_FRAMES};
use crate::{engine_error, GaugeMcpRouter, McpCode, McpError};
use gauge_lang::{print_document, Clock, PrintOptions};
use gauge_model::{Project, Time};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const DEFAULT_FRAME_WIDTH: u32 = 960;
const DEFAULT_SHEET_TILE_WIDTH: u32 = 320;

/// The most catalog entries `look` with `effects` returns.
const MAX_FOUND_FX: usize = 20;

/// How many clip properties `effects` gives.
const MAX_FOUND_PROPERTIES: usize = 6;

#[derive(Clone, Copy)]
struct LookBeside {
    eye: bool,
    flicker: bool,
    match_sensor: bool,
    world: bool,
    geo: bool,
    pick: bool,
}

impl GaugeMcpRouter {
    pub(crate) fn look(&self, arguments: Value) -> Result<Value, McpError> {
        let mut arguments = strip_top_level_nulls(arguments);
        // `world: false`, `flicker: false`, and `geo: false` ask for nothing and are read as not given:
        // none should stop another argument from being accepted alone.
        if let Some(given) = arguments.as_object_mut() {
            for flag in ["world", "flicker", "geo"] {
                if given.get(flag) == Some(&Value::Bool(false)) {
                    given.remove(flag);
                }
            }
        }
        let preset_only = arguments.as_object().is_some_and(|o| o.len() == 1);
        let beside_eye = arguments.as_object().is_some_and(|given| {
            given.keys().all(|name| {
                matches!(
                    name.as_str(),
                    "eye" | "sequence" | "proposal" | "from" | "to"
                )
            })
        });
        let beside_flicker = arguments.as_object().is_some_and(|given| {
            given.keys().all(|name| {
                matches!(
                    name.as_str(),
                    "flicker" | "sequence" | "proposal" | "from" | "to"
                )
            })
        });
        let beside_match_sensor = arguments.as_object().is_some_and(|given| {
            given
                .keys()
                .all(|name| matches!(name.as_str(), "matchSensor" | "sequence" | "proposal"))
        });
        let beside_world = arguments.as_object().is_some_and(|given| {
            given
                .keys()
                .all(|name| matches!(name.as_str(), "world" | "at" | "sequence" | "proposal"))
        });
        let beside_geo = arguments.as_object().is_some_and(|given| {
            given
                .keys()
                .all(|name| matches!(name.as_str(), "geo" | "at" | "sequence" | "proposal"))
        });
        let beside_pick = arguments.as_object().is_some_and(|given| {
            given
                .keys()
                .all(|name| matches!(name.as_str(), "pick" | "sequence" | "proposal"))
        });
        let only_area_beside = arguments.as_object().is_some_and(|o| o.len() == 2);
        let input: LookInput = input(arguments)?;
        if let Some(found) = self.look_up(&input, preset_only, only_area_beside)? {
            return Ok(found);
        }
        if input.media.is_some() && input.sequence.is_some() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`sequence` chooses program frames or what a sequence says; not with `media`",
            ));
        }
        let pass = parse_pass(input.pass.as_deref())?;
        if input.pass.is_some() && has_named_reading(&input) {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`pass` draws program frames or a contact sheet (`at` or `sheet`), not with named analysis queries",
            ));
        }
        let beside = LookBeside {
            eye: beside_eye,
            flicker: beside_flicker,
            match_sensor: beside_match_sensor,
            world: beside_world,
            geo: beside_geo,
            pick: beside_pick,
        };
        if let Some(read) = self.look_named(&input, beside)? {
            return Ok(read);
        }
        asked_together(&input)?;
        if input.media.is_none()
            && input.at.is_empty()
            && !input.transcript
            && !input.audio
            && !input.contrast
            && !input.loudness
            && matches!(input.cuts, None | Some(Toggle::Off))
            && input.track.is_none()
            && input.sheet.is_none()
            && input.pass.is_none()
            && input.sequence.is_none()
            && input.proposal.is_none()
        {
            return self.overview();
        }
        self.look_at_project(&input, pass)
    }

    /// `look` at what is read beside the project, each alone: a font, effects found by what
    /// they do, an effect or a clip property, a file of the project's folder, or a preset.
    /// None where none of them is asked for.
    fn look_up(
        &self,
        input: &LookInput,
        preset_only: bool,
        only_area_beside: bool,
    ) -> Result<Option<Value>, McpError> {
        let area = match input.area.as_deref() {
            Some(name) => Some(gauge_model::Area::parse(name).ok_or_else(|| {
                McpError::new(
                    McpCode::InvalidArguments,
                    format!("no area `{name}`: edit, color, motion, vfx, or image"),
                )
            })?),
            None => None,
        };
        if let Some(name) = &input.skill {
            if !preset_only {
                return Err(McpError::new(McpCode::InvalidArguments, "use skill alone"));
            }
            return self.look_skill(name).map(Some);
        }
        if let Some(topic) = &input.help {
            if !preset_only {
                return Err(McpError::new(McpCode::InvalidArguments, "use help alone"));
            }
            let catalog = self.catalog();
            return look_help(topic, &catalog).map(Some);
        }
        if let Some(font) = &input.font {
            if !preset_only {
                return Err(McpError::new(McpCode::InvalidArguments, "use font alone"));
            }
            return Ok(Some(font_description(font)));
        }
        if let Some(words) = &input.effects {
            if !(preset_only || area.is_some() && only_area_beside) {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "use effects alone, or with area",
                ));
            }
            let catalog = self.catalog();
            return Ok(Some(json!({
                "effects": find_fx(&catalog, words, area),
                "properties": find_properties(words)
            })));
        }
        if area.is_some() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "area narrows effects; pass effects too",
            ));
        }
        if let Some(id) = &input.effect {
            if !preset_only {
                return Err(McpError::new(McpCode::InvalidArguments, "use effect alone"));
            }
            let catalog = self.catalog();
            return effect_reference(&catalog, id).map(Some);
        }
        if let Some(file) = &input.file {
            if !preset_only {
                return Err(McpError::new(McpCode::InvalidArguments, "use file alone"));
            }
            return self.look_at_file(file).map(Some);
        }
        if input.preset.is_some() || input.presets {
            if !preset_only {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "use preset or presets alone",
                ));
            }
            let found = match &input.preset {
                Some(file) => self
                    .inspect_preset(&self.project_at(None)?.1, file)
                    .map(|inspection| json!(inspection)),
                None => self.list_presets(),
            };
            return found.map(Some);
        }
        Ok(None)
    }

    /// `look` at what one argument names, read alone or with the few that say of which
    /// sequence, proposal, or range: where the eye is across cuts, what frames cost, a
    /// signal's keys from a sound, a take held to its guide, a shot, a mesh's file, what shows
    /// and what stands, and recordings lined up. None where none of them is asked for.
    fn look_named(&self, input: &LookInput, beside: LookBeside) -> Result<Option<Value>, McpError> {
        if input.world == Some(true) {
            if !beside.world {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`world` is used alone, or with a single `at`, `sequence`, or `proposal`",
                ));
            }
            if input.at.len() > 1 {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`world` takes at most one `at` position",
                ));
            }
            return self.look_world(input).map(Some);
        }
        if let Some(geo_req) = geo_spreadsheet_asked(input.geo.as_ref())? {
            if !beside.geo {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`geo` is used alone, or with a single `at`, `sequence`, or `proposal`",
                ));
            }
            if input.at.len() > 1 {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`geo` takes at most one `at` position",
                ));
            }
            return self.look_geo_spreadsheet(input, geo_req).map(Some);
        }
        if let Some(pick) = &input.pick {
            if !beside.pick {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`pick` is used alone, or with `sequence` or `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            return self
                .look_pick(
                    &project,
                    input.sequence.as_deref(),
                    revision,
                    input.proposal.as_deref(),
                    pick,
                )
                .map(Some);
        }
        if let Some(subjects) = eye_subjects(input.eye.as_ref())? {
            if !beside.eye {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`eye` is of the cuts of a sequence's picture, and is used alone, or with `sequence`, `proposal`, `from`, or `to`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            return self
                .cuts_seen(&project, revision, input, &subjects)
                .map(Some);
        }
        if let Some(flicker_opts) = flicker_asked(input.flicker.as_ref())? {
            if !beside.flicker {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`flicker` measures temporal stability of a sequence, and is used alone, or with `sequence`, `proposal`, `from`, or `to`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            return self
                .look_flicker(
                    &project,
                    input.sequence.as_deref(),
                    revision,
                    input.from.as_deref(),
                    input.to.as_deref(),
                    flicker_opts,
                )
                .map(Some);
        }
        if input.cost {
            if input.media.is_some() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`cost` is of program frames, not with `media`",
                ));
            }
            if input.at.is_empty() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`cost` is of the frames at `at`: pass the positions to read",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            return self
                .frame_costs(&project, input.sequence.as_deref(), revision, &input.at)
                .map(Some);
        }
        if let Some(signal) = &input.signal {
            if input.media.is_some() || !input.at.is_empty() || input.sequence.is_some() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`signal` names its clips, and is used alone or with `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            return self.signal_from_sound(&project, revision, signal).map(Some);
        }
        if let Some(take) = &input.follows {
            if input.media.is_some() || !input.at.is_empty() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`follows` names its media, and is used alone, or with `sequence` or `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            return self
                .take_follows(&project, input.sequence.as_deref(), revision, take)
                .map(Some);
        }
        if let Some(held) = &input.held {
            if input.media.is_some() || !input.at.is_empty() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`held` names a take and its depth, and is used alone, or with `sequence` or `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            return self
                .take_held(&project, input.sequence.as_deref(), revision, held)
                .map(Some);
        }
        if let Some(placed) = &input.placed {
            if input.media.is_some() || !input.at.is_empty() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`placed` names its take and its clip, and is used alone, or with `sequence` or `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            return self
                .take_placed(&project, input.sequence.as_deref(), revision, placed)
                .map(Some);
        }
        if input.graph.is_some() || input.takes.is_some() {
            return self.look_at_shot(input).map(Some);
        }
        if let Some(mesh) = &input.mesh {
            if input.media.is_some() || !input.at.is_empty() || input.sequence.is_some() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`mesh` names its clip, and is used alone or with `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            let mut out = self.mesh_file(&project, revision, mesh)?;
            if mesh.stage
                && let Some(script) = out.get("script").and_then(Value::as_str).map(str::to_owned)
            {
                let clip_seq = project
                    .locate(&mesh.clip)
                    .map(|at| project.sequences[at.sequence].id.as_str())
                    .or_else(|| {
                        project.sequences.iter().find_map(|s| {
                            s.world
                                .as_ref()
                                .and_then(|w| w.physics.as_deref())
                                .and_then(|p| {
                                    p.domains
                                        .iter()
                                        .any(|d| d.id() == mesh.clip)
                                        .then_some(s.id.as_str())
                                })
                        })
                    });
                self.stage_solver_script(
                    &mut out,
                    &script,
                    &project,
                    clip_seq,
                    input.proposal.as_deref(),
                )?;
            }
            return Ok(Some(out));
        }
        if input.shows || input.stands || input.interactions {
            return self.look_shows(input).map(Some);
        }
        if let Some(direct) = &input.direct {
            if input.media.is_some() || !input.at.is_empty() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`direct` solves physics trajectories, camera paths, or actor avoidance, and is used alone or with `sequence` or `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            let mut out =
                self.direct_scene(&project, input.sequence.as_deref(), revision, direct)?;
            if direct.stage
                && let Some(script) = out.get("script").and_then(Value::as_str).map(str::to_owned)
            {
                self.stage_solver_script(
                    &mut out,
                    &script,
                    &project,
                    input.sequence.as_deref(),
                    input.proposal.as_deref(),
                )?;
            }
            return Ok(Some(out));
        }
        if let Some(proxy) = &input.proxy {
            if input.media.is_some() || !input.at.is_empty() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`proxy` verifies, fits, or selects reference views of a 4D proxy scene, and is used alone or with `sequence` or `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            let mut out = self.look_proxy(&project, input.sequence.as_deref(), revision, proxy)?;
            if proxy.stage {
                const SCRIPT_KEYS: [&str; 5] = ["autoBlock", "lift", "fitTrack", "fit", "fitScene"];
                let has_script_op = SCRIPT_KEYS.iter().any(|k| out.get(*k).is_some());
                let scripts: Vec<String> = SCRIPT_KEYS
                    .iter()
                    .filter_map(|k| out.get(*k)?.get("script")?.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect();
                if !scripts.is_empty() {
                    let combined = scripts.join("\n");
                    self.stage_solver_script(
                        &mut out,
                        &combined,
                        &project,
                        input.sequence.as_deref(),
                        input.proposal.as_deref(),
                    )?;
                } else if has_script_op {
                    out["staged"] = json!({ "status": "unchanged" });
                }
            }
            return Ok(Some(out));
        }
        if let Some(match_grade) = &input.match_grade {
            if input.media.is_some() || !input.at.is_empty() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`matchGrade` solves an ASC CDL match grade, and is used alone or with `sequence` or `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            let mut out =
                self.match_grade_clip(&project, input.sequence.as_deref(), revision, match_grade)?;
            if match_grade.stage
                && let Some(script) = out.get("script").and_then(Value::as_str).map(str::to_owned)
            {
                self.stage_solver_script(
                    &mut out,
                    &script,
                    &project,
                    input.sequence.as_deref(),
                    input.proposal.as_deref(),
                )?;
            }
            return Ok(Some(out));
        }
        if let Some(match_sensor) = &input.match_sensor {
            if !beside.match_sensor {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`matchSensor` solves an L5 optical/grain match, and is used alone or with `sequence` or `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            let mut out = self.match_sensor_clip(
                &project,
                input.sequence.as_deref(),
                revision,
                match_sensor,
            )?;
            if match_sensor.stage {
                if let Some(script) = out
                    .get("script")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                {
                    self.stage_solver_script(
                        &mut out,
                        &script,
                        &project,
                        input.sequence.as_deref(),
                        input.proposal.as_deref(),
                    )?;
                } else {
                    out["staged"] = json!({"status": "unchanged"});
                }
            }
            return Ok(Some(out));
        }
        if let Some(fit) = &input.fit {
            if input.media.is_some() || !input.at.is_empty() || input.track_camera.is_some() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`fit` solves a 7-DoF/4D rigid adjoint fit, and is used alone or with `sequence` or `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            let mut out = self.look_fit(
                &project,
                input.sequence.as_deref(),
                revision,
                input.proposal.as_deref(),
                fit,
            )?;
            if fit.stage
                && let Some(script) = out
                    .get("fit")
                    .and_then(|v| v.get("script"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            {
                self.stage_solver_script(
                    &mut out,
                    &script,
                    &project,
                    input.sequence.as_deref(),
                    input.proposal.as_deref(),
                )?;
            }
            return Ok(Some(out));
        }
        if let Some(tc) = &input.track_camera {
            if input.media.is_some() || !input.at.is_empty() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`trackCamera` tracks camera motion on the sequence, and is used alone or with `sequence` or `proposal`",
                ));
            }
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            let mut out = self.look_track_camera(
                &project,
                input.sequence.as_deref(),
                revision,
                input.proposal.as_deref(),
                tc,
            )?;
            if tc.stage
                && let Some(script) = out
                    .get("trackCamera")
                    .and_then(|v| v.get("script"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            {
                self.stage_solver_script(
                    &mut out,
                    &script,
                    &project,
                    input.sequence.as_deref(),
                    input.proposal.as_deref(),
                )?;
            }
            return Ok(Some(out));
        }
        if !input.sync.is_empty() {
            let (revision, project) = self.project_at(input.proposal.as_deref())?;
            return self.line_up(&project, revision, &input.sync).map(Some);
        }
        Ok(None)
    }

    /// `look` with `graph` or `takes`: a shot as the editor's graph shows it, or its takes
    /// held to its guide.
    fn look_at_shot(&self, input: &LookInput) -> Result<Value, McpError> {
        if (input.graph.is_some() && input.takes.is_some())
            || input.media.is_some()
            || !input.at.is_empty()
            || input.sequence.is_some()
        {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`graph` and `takes` name a media: each is used alone, or with `proposal`",
            ));
        }
        let (revision, project) = self.project_at(input.proposal.as_deref())?;
        let mut result = match (&input.graph, &input.takes) {
            (Some(media), _) => self.shot_graph(&project, media)?,
            (_, Some(media)) => self.shot_takes(&project, media)?,
            _ => unreachable!("one of them is given"),
        };
        result["revision"] = json!(revision);
        if let Some(id) = &input.proposal {
            result["proposal"] = json!(id);
        }
        Ok(result)
    }

    /// `look` with `shows`, `stands`, or `interactions`: what shows of each clip on the frames
    /// at `at`, what each clip in depth stands on, and/or the full-shot kinetic interaction report.
    fn look_shows(&self, input: &LookInput) -> Result<Value, McpError> {
        if input.media.is_some() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                if input.shows {
                    "`shows` is of program frames, not with `media`"
                } else if input.interactions {
                    "`interactions` is of a program's sequence, not with `media`"
                } else {
                    "`stands` is of the clips in depth of a program's sequence, not with `media`"
                },
            ));
        }
        if input.shows && input.at.is_empty() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`shows` is of the frames at `at`: pass the positions to read",
            ));
        }
        let (revision, project) = self.project_at(input.proposal.as_deref())?;
        let sequence = input.sequence.as_deref();
        let mut result = if input.shows {
            self.frames_show(&project, sequence, revision, &input.at)?
        } else {
            json!({
                "sequence": program(&project, sequence)?.id.to_string(),
                "revision": revision,
            })
        };
        if input.stands {
            result["stands"] = self.clips_stand(&project, sequence, &input.at)?;
        }
        if input.interactions {
            let catalog = self.catalog();
            let report = gauge_engine::analysis::interaction_report::report_project_with_catalog(
                &project,
                &catalog,
                sequence,
                &gauge_engine::analysis::interaction_report::ReportOptions::default(),
            )
            .map_err(engine_error)?;
            result["interactions"] = serde_json::to_value(&report)
                .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
        }
        Ok(result)
    }

    /// `look` at the sequence or a media of the project, or of what a pending proposal would
    /// make of it.
    fn look_at_project(
        &self,
        input: &LookInput,
        pass: gauge_model::Pass,
    ) -> Result<Value, McpError> {
        let (revision, project) = self.project_at(input.proposal.as_deref())?;
        let default_width = if input.sheet.is_some() {
            DEFAULT_SHEET_TILE_WIDTH
        } else {
            DEFAULT_FRAME_WIDTH
        };
        let width = input.width.unwrap_or(default_width).clamp(64, 1920);
        if input.loudness {
            // Of the sequence only, which it says of a look that asks more.
            return self.program_loudness(&project, revision, input);
        }
        if let Some(pauses) = cuts_asked(input.cuts.as_ref())? {
            return self.program_cuts(&project, revision, input, pauses);
        }
        let mut result = match input.media.as_deref() {
            None if input.contrast => self.program_contrast(&project, revision, input)?,
            None if input.track.is_some() => self.program_track(&project, revision, input)?,
            None if input.transcript => self.program_transcript(&project, revision, input)?,
            None if input.audio => self.program_audio(&project, revision, input)?,
            None if input.sheet.is_some() => {
                self.program_sheet(&project, revision, input, width, pass)?
            }
            None if input.at.is_empty() => {
                self.document_shown(&project, revision, input.proposal.is_some())
            }
            None if input.scopes => self.scopes_beside(&project, revision, input)?,
            None => self.program_frames(
                &project,
                input.sequence.as_deref(),
                revision,
                &input.at,
                width,
                pass,
            )?,
            Some(media_id) => self.look_at_media(&project, media_id, input, width)?,
        };
        if let Some(id) = &input.proposal {
            result["proposal"] = json!(id);
        }
        Ok(result)
    }

    /// The annotated document of `project`, and what it would have made: `waiting` where it
    /// is what a proposal would make, which makes nothing until it is accepted.
    fn document_shown(&self, project: &Project, revision: u64, waiting: bool) -> Value {
        let catalog = self.catalog();
        let mut shown = json!({
            "revision": revision,
            "document": print_document(project, &catalog, PrintOptions { annotate: true }),
        });
        // What it would have made, as `look` with no arguments says of the project:
        // of a proposal, with what would refuse the making once it is accepted.
        let to_make = self.to_make(project, waiting);
        if !to_make.is_empty() {
            shown["toMake"] = json!(to_make);
        }
        shown
    }

    /// The project's compact `< 4 KB` Sovereign 4D World Matrix Sheet, as `gauge world sheet`
    /// prints it for the project's folder and from the same reading
    /// ([`gauge_engine::analysis::world_sheet`]): of the document's camera, lights, meshes and 3D
    /// titles and the `.glb` files they name, evaluated at `at` (default `Time::ZERO`) on
    /// `sequence` (default first sequence) of the accepted project or `proposal`.
    /// `{"exists": false}` where the folder holds no world.
    pub(super) fn look_world(&self, input: &LookInput) -> Result<Value, McpError> {
        let (_, project) = self.project_at(input.proposal.as_deref())?;
        let (seq_id, at) = if input.sequence.is_some() || !input.at.is_empty() {
            let seq = program(&project, input.sequence.as_deref())?;
            let at = match input.at.first() {
                Some(raw) => {
                    let t = program_position(&project, seq, raw)?;
                    if t.is_negative() {
                        return Err(McpError::new(
                            McpCode::InvalidArguments,
                            format!("`world` `at` position `{raw}` is before 0"),
                        ));
                    }
                    t
                }
                None => Time::ZERO,
            };
            (Some(seq.id.as_str()), at)
        } else {
            (None, Time::ZERO)
        };
        let sheet =
            gauge_engine::analysis::world_sheet::sheet_of_at(&project, &self.dir, seq_id, at)
                .map_err(engine_error)?;
        Ok(sheet.unwrap_or_else(|| json!({ "exists": false })))
    }

    /// 4-class Geometry Spreadsheet (Detail / Primitive / Point / Vertex) for `gen=mesh@1` clips.
    pub(super) fn look_geo_spreadsheet(
        &self,
        input: &LookInput,
        req: GeoSpreadsheetWith,
    ) -> Result<Value, McpError> {
        let (revision, project) = self.project_at(input.proposal.as_deref())?;
        let seq = program(&project, input.sequence.as_deref())?;
        let at = match input.at.first() {
            Some(raw) => {
                let t = program_position(&project, seq, raw)?;
                if t.is_negative() {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        format!("`geo` `at` position `{raw}` is before 0"),
                    ));
                }
                t
            }
            None => Time::ZERO,
        };
        let rows = req.rows.unwrap_or(16).clamp(1, 256);
        let clips = gauge_compose::sequence_geo_spreadsheets(seq, req.clip.as_deref(), at, rows);
        Ok(json!({
            "schema": "gauge.geo.spreadsheet.v1",
            "revision": revision,
            "sequence": seq.id.as_str(),
            "at": at.seconds(),
            "clips": clips,
        }))
    }

    /// O(1) hard-edged `Pass::Ids` pixel pick at normalized `{x, y, at?}` returning the hit clip id.
    fn look_pick(
        &self,
        project: &Project,
        sequence: Option<&str>,
        revision: u64,
        proposal: Option<&str>,
        pick: &PickInput,
    ) -> Result<Value, McpError> {
        if !pick.x.is_finite()
            || !pick.y.is_finite()
            || !(0.0..=1.0).contains(&pick.x)
            || !(0.0..=1.0).contains(&pick.y)
        {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`pick.x` and `pick.y` must be finite normalized coordinates in 0.0..=1.0",
            ));
        }
        let catalog = self.catalog();
        let mut resolved = project.clone();
        gauge_runtime::resolve_media_paths_with_catalog(&mut resolved, &catalog, &self.dir);
        let seq = program(&resolved, sequence)?;
        let time = match pick.at.as_deref() {
            Some(raw) => {
                let t = program_position(&resolved, seq, raw)?;
                if t.is_negative() {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        format!("`pick.at` position `{raw}` is before 0"),
                    ));
                }
                t
            }
            None => Time::ZERO,
        };
        let clip = crate::three_d::pick_clip_at_sequence_with_catalog(
            &resolved,
            &catalog,
            Some(seq.id.as_str()),
            time.seconds(),
            pick.x,
            pick.y,
        )
        .map_err(|why| McpError::new(McpCode::RenderFailed, why))?;
        let clock = Clock::of_sequence(seq);
        let mut out = json!({
            "sequence": seq.id.as_str(),
            "revision": revision,
            "at": clock.print_position(time),
            "x": pick.x,
            "y": pick.y,
            "clip": clip,
        });
        if let Some(id) = proposal {
            out["proposal"] = json!(id);
        }
        Ok(out)
    }

    /// Stage a solver-generated `.gauge` edit script as a reviewable proposal (extending
    /// `proposal` when given) and attach the outcome under `"staged"`.
    ///
    /// Staging failures (such as `NO_CHANGE` when the clip already matches the solved pose, or
    /// `PROPOSAL_PENDING` when another proposal is open) are recorded inside `"staged"` rather
    /// than discarding the computed solver metrics and `script`.
    fn stage_solver_script(
        &self,
        out: &mut Value,
        script: &str,
        project: &Project,
        sequence: Option<&str>,
        proposal: Option<&str>,
    ) -> Result<(), McpError> {
        let trimmed = script.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let target_seq = sequence.or_else(|| project.sequences.first().map(|s| s.id.as_str()));
        let needs_use = project.sequences.len() > 1
            && target_seq.is_some()
            && !trimmed
                .lines()
                .next()
                .is_some_and(|line| line.trim_start().starts_with("use "));
        let effective = if needs_use {
            format!("use {}\n{trimmed}", target_seq.expect("checked"))
        } else {
            trimmed.to_owned()
        };
        let mut args = json!({ "script": effective });
        if let Some(id) = proposal {
            args["extend"] = json!(id);
        }
        out["staged"] = match self.edit(args) {
            Ok(staged) => staged,
            Err(err) if err.code == McpCode::NoChange => json!({ "status": "unchanged" }),
            Err(err) => json!({
                "status": "failed",
                "code": err.code.as_str(),
                "error": err.message,
            }),
        };
        Ok(())
    }

    /// Load a bundled or project playbook on demand, or list all skills when `name` is empty.
    fn look_skill(&self, name: &str) -> Result<Value, McpError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            let skills: Vec<Value> = self
                .skills
                .iter()
                .map(|skill| json!({"name": skill.name, "description": skill.description}))
                .collect();
            return Ok(json!({
                "skills": skills,
                "hint": "Call `look` with `skill: \"<name>\"` (or read `gauge://skill/<name>`) for the full playbook.",
            }));
        }
        let skill = gauge_skills::find_skill(&self.skills, trimmed).ok_or_else(|| {
            let names: Vec<&str> = self.skills.iter().map(|s| s.name.as_str()).collect();
            McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "unknown skill `{trimmed}`; available: {}",
                    if names.is_empty() {
                        "(none)".to_owned()
                    } else {
                        names.join(", ")
                    }
                ),
            )
        })?;
        Ok(json!({
            "skill": skill.name,
            "description": skill.description,
            "body": gauge_skills::format_skill(skill),
        }))
    }

    /// `look` with `scopes`: what they read at `at`, of a proposal beside what the project
    /// reads there.
    fn scopes_beside(
        &self,
        project: &Project,
        revision: u64,
        input: &LookInput,
    ) -> Result<Value, McpError> {
        // Of a proposal, with what the project reads there beside it.
        let before = match &input.proposal {
            Some(_) => self.project_at(None).ok().map(|(_, project)| project),
            None => None,
        };
        self.program_scopes(
            project,
            before.as_ref(),
            input.sequence.as_deref(),
            revision,
            &input.at,
        )
    }

    /// `look` with `media`: a contact sheet of it, its index, or its frames at `at`.
    fn look_at_media(
        &self,
        project: &Project,
        media_id: &str,
        input: &LookInput,
        width: u32,
    ) -> Result<Value, McpError> {
        let media = project.media(media_id).ok_or_else(|| {
            McpError::new(
                McpCode::UnknownMedia,
                format!(
                    "no media `{media_id}` in the project{}",
                    self.in_pending(media_id, "proposal")
                ),
            )
        })?;
        if input.sheet.is_some() {
            self.source_sheet(media, input, width)
        } else if input.at.is_empty() {
            self.media_index(project, media, input)
        } else {
            self.source_frames(media, &input.at, width)
        }
    }
}

/// Load an on-demand tool/workflow manual by topic name, or list topics when empty.
fn look_help(topic: &str, catalog: &gauge_model::Catalog) -> Result<Value, McpError> {
    let trimmed = topic.trim();
    if trimmed.is_empty() {
        return Ok(super::manual::list_topics());
    }
    let (summary, body) = super::manual::lookup(trimmed, catalog).ok_or_else(|| {
        McpError::new(
            McpCode::InvalidArguments,
            format!(
                "unknown help topic `{trimmed}`; available: {}",
                super::manual::topic_names()
            ),
        )
    })?;
    Ok(json!({
        "topic": trimmed,
        "summary": summary,
        "body": body,
    }))
}

/// Parse an optional G-buffer render pass for `look` program frame / contact sheet capture.
fn parse_pass(given: Option<&str>) -> Result<gauge_model::Pass, McpError> {
    match given {
        None => Ok(gauge_model::Pass::Picture),
        Some(name) => gauge_model::Pass::parse(name.trim()).ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "unknown pass `{name}`: picture, clay, cue, depth, relative, normals, motion, or ids"
                ),
            )
        }),
    }
}

/// Whether `input` asks for one of the named analysis queries handled by [`GaugeMcpRouter::look_named`].
fn has_named_reading(input: &LookInput) -> bool {
    input.world == Some(true)
        || !matches!(input.geo, None | Some(Toggle::Off))
        || input.pick.is_some()
        || !matches!(input.eye, None | Some(Toggle::Off))
        || input.cost
        || input.signal.is_some()
        || input.follows.is_some()
        || input.held.is_some()
        || input.placed.is_some()
        || input.graph.is_some()
        || input.takes.is_some()
        || input.mesh.is_some()
        || input.shows
        || input.stands
        || input.interactions
        || input.direct.is_some()
        || input.proxy.is_some()
        || input.match_grade.is_some()
        || input.match_sensor.is_some()
        || !matches!(input.flicker, None | Some(Toggle::Off))
        || input.fit.is_some()
        || input.track_camera.is_some()
        || !input.sync.is_empty()
}

fn flicker_asked(
    given: Option<&Toggle<FlickerWith>>,
) -> Result<Option<Option<&FlickerWith>>, McpError> {
    match given {
        None | Some(Toggle::Off) => Ok(None),
        Some(Toggle::On) => Ok(Some(None)),
        Some(Toggle::With(with)) => Ok(Some(Some(with))),
        Some(Toggle::Wrong) => Err(McpError::new(
            McpCode::InvalidArguments,
            "`flicker` takes `true`, `false`, or `{\"maxFrames\"?, \"compensateCamera\"?, \"regions\"?}`",
        )),
    }
}

fn geo_spreadsheet_asked(
    given: Option<&Toggle<GeoSpreadsheetWith>>,
) -> Result<Option<GeoSpreadsheetWith>, McpError> {
    match given {
        None | Some(Toggle::Off) => Ok(None),
        Some(Toggle::On) => Ok(Some(GeoSpreadsheetWith::default())),
        Some(Toggle::With(with)) => Ok(Some(GeoSpreadsheetWith {
            clip: with.clip.clone(),
            rows: with.rows,
        })),
        Some(Toggle::Wrong) => Err(McpError::new(
            McpCode::InvalidArguments,
            "`geo` takes `true`, `false`, or `{\"clip\"?, \"rows\"?}`",
        )),
    }
}

/// Refuses a `look` at the sequence or a media whose arguments do not go together, before
/// anything is read.
fn asked_together(input: &LookInput) -> Result<(), McpError> {
    if input.pass.is_some()
        && (input.media.is_some()
            || input.scopes
            || input.transcript
            || input.audio
            || input.contrast
            || input.loudness
            || input.track.is_some()
            || cuts_asked(input.cuts.as_ref())?.is_some()
            || (input.at.is_empty() && input.sheet.is_none()))
    {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "`pass` draws program frames (`at`) or a contact sheet (`sheet`), not with `media`, `scopes`, `transcript`, `audio`, `contrast`, `loudness`, `cuts`, or `track`",
        ));
    }
    if input.track.is_some() && (input.media.is_some() || !input.at.is_empty()) {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "track follows the program over `from`–`to`; not with `media` or `at`",
        ));
    }
    let ranged = input.transcript
        || input.audio
        || input.sheet.is_some()
        || input.media.is_some()
        || input.track.is_some()
        || input.contrast
        || cuts_asked(input.cuts.as_ref())?.is_some();
    if !ranged && (input.from.is_some() || input.to.is_some()) {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "from and to choose a range for `transcript`, `audio`, `sheet`, `contrast`, `cuts`, `eye`, `flicker`, or a media's onsets",
        ));
    }
    if let Some(count) = input.sheet {
        if !(2..=MAX_SHEET_FRAMES).contains(&count) {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("a sheet has 2 to {MAX_SHEET_FRAMES} frames"),
            ));
        }
        if input.transcript || input.audio || !input.at.is_empty() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "pass one of `sheet`, `at`, `transcript`, or `audio`",
            ));
        }
    }
    if input.media.is_none() && input.transcript && !input.at.is_empty() {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "pass `at` for frames or `transcript` for what is said, not both",
        ));
    }
    if input.audio && !input.at.is_empty() {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "pass `at` for frames or `audio` for raw sound, not both",
        ));
    }
    if input.words && !input.transcript {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "words times a transcript; pass transcript: true",
        ));
    }
    if input.scopes
        && (input.at.is_empty()
            || input.media.is_some()
            || input.transcript
            || input.audio
            || input.sheet.is_some())
    {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "scopes read the program at `at`; pass `at`, and not `media`, `transcript`, `audio`, or `sheet`",
        ));
    }
    if input.facts && input.media.is_none() {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "facts are of a media; pass `media`",
        ));
    }
    if input.contrast
        && (input.media.is_some()
            || !input.at.is_empty()
            || input.transcript
            || input.audio
            || input.sheet.is_some()
            || input.track.is_some()
            || input.scopes)
    {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "contrast reads the sequence's text; pass only `from`, `to`, `sequence`, or `proposal`",
        ));
    }
    if input.at.len() > MAX_LOOK_FRAMES {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("look shows at most {MAX_LOOK_FRAMES} frames at a time"),
        ));
    }
    // A transcript nothing here can make is refused now, not after the media is indexed
    // or the program's sound rendered for it. Raw `audio: true` needs no transcriber.
    if input.transcript {
        gauge_engine::transcription_available().map_err(engine_error)?;
    }
    Ok(())
}

/// What `cuts` is given: nothing where it is not asked for, and else from what length a pause
/// is listed, in seconds.
fn cuts_asked(given: Option<&Toggle<CutsWith>>) -> Result<Option<f64>, McpError> {
    let wrong = || {
        McpError::new(
            McpCode::InvalidArguments,
            format!(
                "`cuts` is `true`, or says from what length a pause is listed, as {{\"pauses\": 0.5}}: \
                 seconds, {} or more",
                gauge_qc::cuts::LEAST_PAUSE_SECONDS
            ),
        )
    };
    match given {
        None | Some(Toggle::Off) => Ok(None),
        Some(Toggle::On | Toggle::With(CutsWith { pauses: None })) => {
            Ok(Some(gauge_qc::cuts::KEPT_PAUSE_SECONDS))
        }
        Some(Toggle::With(CutsWith {
            pauses: Some(seconds),
        })) if *seconds >= gauge_qc::cuts::LEAST_PAUSE_SECONDS => Ok(Some(*seconds)),
        Some(Toggle::With(_) | Toggle::Wrong) => Err(wrong()),
    }
}

/// What `eye` is given: nothing where it is not asked for, and else what the eye is on in
/// each shot it names, a clip of the shot's guide by the shot's media.
fn eye_subjects(
    given: Option<&Toggle<EyeWith>>,
) -> Result<Option<BTreeMap<String, String>>, McpError> {
    let wrong = || {
        McpError::new(
            McpCode::InvalidArguments,
            "`eye` is `true`, or names what the eye is on in a shot whose steps do not, as {\"subjects\": {\"<media>\": \"<clip of its guide>\"}}",
        )
    };
    match given {
        None | Some(Toggle::Off) => Ok(None),
        Some(Toggle::On) => Ok(Some(BTreeMap::new())),
        Some(Toggle::With(EyeWith { subjects })) => Ok(Some(subjects.clone().unwrap_or_default())),
        Some(Toggle::Wrong) => Err(wrong()),
    }
}

/// What `look` says of a font: its faces, their weights, axes and the OpenType features each has,
/// or the families a name no font has could mean. A face's own name ("Inter Black") or a family
/// written with a style ("NanumSquare Bold") is its family, with the style it names.
fn font_description(wanted: &str) -> Value {
    use gauge_text::fonts;
    // Four places say all a font does, where a float says it with noise.
    let place = |value: f32| (f64::from(value) * 10000.0).round() / 10000.0;
    let named = fonts::family_named(gauge_qc::text_lint::family_of(wanted));
    let faces = named
        .as_ref()
        .map(|(family, _)| fonts::faces_of(family))
        .unwrap_or_default();
    if faces.is_empty() {
        fonts::scan_system();
        let words = wanted.trim().to_lowercase();
        // A name with a dot in front is the system's own, and it does not offer them.
        let families: Vec<String> = fonts::families()
            .into_iter()
            .map(|(name, _)| name)
            .filter(|name| !name.starts_with('.') && name.to_lowercase().contains(&words))
            .collect();
        return json!({"font": wanted, "found": false, "families": families});
    }
    let faces: Vec<Value> = faces
        .iter()
        .map(|face| {
            let axes: Vec<Value> = face
                .axes()
                .iter()
                .map(|axis| {
                    json!({
                        "tag": String::from_utf8_lossy(&axis.tag),
                        "min": place(axis.min),
                        "default": place(axis.default),
                        "max": place(axis.max),
                    })
                })
                .collect();
            let mut described = json!({
                "style": face.info.style,
                "weight": face.info.weight,
                "italic": face.info.italic,
                "axes": axes,
                "features": face.features().iter().map(|tag| String::from_utf8_lossy(tag).into_owned()).collect::<Vec<_>>(),
            });
            if face.info.color {
                described["color"] = json!(true);
            }
            described
        })
        .collect();
    let (family, style) = named.unwrap_or_default();
    let mut described = json!({"font": family, "found": true, "faces": faces});
    if let Some(style) = style {
        described["style"] = json!(style);
    }
    described
}

/// What `look` with `effect` says of `id`: a clip property's reference, or every parameter of
/// an effect, transition, or generator of the catalog.
fn effect_reference(catalog: &gauge_model::Catalog, id: &str) -> Result<Value, McpError> {
    if let Some(property) = clip_properties().find(|param| param.name == id) {
        return Ok(json!({
            "property": property.name,
            "reference": gauge_lang::property_reference(property),
        }));
    }
    // The reference names each with its version, as documents do: `title@1` is `title`,
    // and a version this Gauge does not read is said as a document's would be.
    let (id, version) = match id.split_once('@') {
        Some(_) => {
            let (id, version) = gauge_lang::parse_fx_ref(id)
                .map_err(|message| McpError::new(McpCode::InvalidArguments, message))?;
            (id.to_string(), version)
        }
        None => (id.to_owned(), None),
    };
    let id = id.as_str();
    if version.is_none()
        && let Some(entry) = gauge_model::kernel_stdlib::get(id)
    {
        let host_fx = entry.kind.host_fx();
        let is_surface = entry.kind == gauge_model::kernel_stdlib::KernelStdlibKind::Surface;
        let invoke = if is_surface {
            format!("{host_fx} op=surface stdlib=\"{}\"", entry.id)
        } else {
            format!("{host_fx} stdlib={}", entry.id)
        };
        let reference = format!(
            "{} (via `{invoke}`)\n  {}\n  defaults: p0={} p1={} p2={} p3={} p4={} p5={} p6={} p7={}",
            entry.id,
            entry.summary,
            entry.defaults[0],
            entry.defaults[1],
            entry.defaults[2],
            entry.defaults[3],
            entry.defaults[4],
            entry.defaults[5],
            entry.defaults[6],
            entry.defaults[7],
        );
        let mut out = json!({
            "effect": entry.id,
            "host_fx": host_fx,
            "stdlib": entry.id,
            "kind": entry.kind.name(),
            "category": "Kernel stdlib",
            "area": entry.area().name(),
            "engine": "gauge",
            "defaults": entry.defaults,
            "reference": reference,
        });
        if is_surface {
            out["op"] = json!("surface");
        }
        return Ok(out);
    }
    let fx = catalog.fx(id).ok_or_else(|| {
        let names = catalog
            .all()
            .map(|fx| fx.id.as_str())
            .chain(gauge_model::kernel_stdlib::ALL.iter().map(|entry| entry.id))
            .chain(clip_properties().map(|param| param.name.as_str()));
        let message = match gauge_model::catalog::nearest(id, names) {
            Some(near) => {
                format!("no effect `{id}` in the catalog; did you mean `{near}`?")
            }
            None => format!("no effect `{id}` in the catalog; `effects` finds one by what it does"),
        };
        McpError::new(McpCode::InvalidArguments, message)
    })?;
    if let Some(version) = version {
        fx.reads(version)
            .map_err(|message| McpError::new(McpCode::InvalidArguments, message))?;
    }
    Ok(json!({
        "effect": fx.id.as_str(),
        "category": fx.category,
        "area": fx.area().name(),
        "engine": fx.engine.name(),
        "reference": gauge_lang::fx_reference(fx),
    }))
}

/// Catalog and kernel-stdlib entries matching `words`, by how many of the words their id,
/// category, and doc contain, then in catalog order.
fn find_fx(
    catalog: &gauge_model::Catalog,
    words: &str,
    area: Option<gauge_model::Area>,
) -> Vec<Value> {
    let words: Vec<String> = words
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect();
    let score_text = |haystack: &str| -> usize {
        let whole: Vec<&str> = haystack
            .split(|c: char| !c.is_alphanumeric())
            .filter(|word| !word.is_empty())
            .collect();
        // A word found whole counts twice what one found inside another
        // does: `glow` over `glowing`.
        words
            .iter()
            .map(|word| {
                if whole.contains(&word.as_str()) {
                    2
                } else if haystack.contains(word.as_str()) {
                    1
                } else {
                    0
                }
            })
            .sum()
    };
    let mut found: Vec<(usize, Value)> = catalog
        .all()
        .filter(|fx| area.is_none_or(|area| fx.area() == area))
        .filter_map(|fx| {
            // What its parameters are for counts too: a light is what casts a shadow.
            let params: String = fx
                .params
                .iter()
                .map(|param| format!(" {} {}", param.name, param.doc))
                .collect();
            let haystack = format!("{} {} {}{params}", fx.id, fx.category, fx.doc).to_lowercase();
            let score = score_text(&haystack);
            (score > 0).then(|| {
                (
                    score,
                    json!({
                        "id": fx.id.as_str(),
                        "kind": fx.kind.name(),
                        "category": fx.category,
                        "area": fx.area().name(),
                        "doc": fx.doc,
                    }),
                )
            })
        })
        .collect();
    for entry in gauge_model::kernel_stdlib::ALL
        .iter()
        .filter(|entry| area.is_none_or(|area| entry.area() == area))
    {
        let haystack = format!(
            "{} {} {} kernel stdlib {}",
            entry.id,
            entry.kind.name(),
            entry.kind.host_fx(),
            entry.summary
        )
        .to_lowercase();
        let score = score_text(&haystack);
        if score > 0 {
            let mut item = json!({
                "id": entry.id,
                "kind": entry.kind.name(),
                "host_fx": entry.kind.host_fx(),
                "stdlib": entry.id,
                "category": "Kernel stdlib",
                "area": entry.area().name(),
                "doc": entry.summary,
            });
            if entry.kind == gauge_model::kernel_stdlib::KernelStdlibKind::Surface {
                item["op"] = json!("surface");
            }
            found.push((score, item));
        }
    }
    found.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
    found
        .into_iter()
        .take(MAX_FOUND_FX)
        .map(|(_, entry)| entry)
        .collect()
}

/// The clip properties, of pictures and of sound.
fn clip_properties() -> impl Iterator<Item = &'static gauge_model::ParamDef> {
    [gauge_model::Domain::Video, gauge_model::Domain::Audio]
        .into_iter()
        .flat_map(|domain| gauge_model::Catalog::builtin().props(domain).iter())
}

/// The clip properties whose name or guidance match `words`, best first: what no effect does, such as a
/// `bevel`, is found the way an effect is.
fn find_properties(words: &str) -> Vec<Value> {
    let words: Vec<String> = words
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect();
    let mut found: Vec<(usize, &gauge_model::ParamDef)> = clip_properties()
        .filter_map(|param| {
            let haystack = format!("{} {}", param.name, param.doc).to_lowercase();
            let score = words
                .iter()
                .filter(|word| haystack.contains(word.as_str()))
                .count();
            (score > 0).then_some((score, param))
        })
        .collect();
    found.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
    found
        .into_iter()
        .take(MAX_FOUND_PROPERTIES)
        .map(|(_, param)| json!({"id": param.name, "reference": gauge_lang::property_reference(param)}))
        .collect()
}
