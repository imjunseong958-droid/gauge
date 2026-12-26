//! A project's brand: its colors, its fonts, how it speaks, and the words it
//! uses and keeps away from, said once.
//!
//! A person who makes many pieces for one name sets the same two fonts and
//! the same handful of colors on every title, and an agent asked for a title
//! has nothing to go by but the footage. So the project says them once, in
//! `brand.gaugebrand` in its own folder:
//!
//! ```text
//! gauge-brand 1
//! color ember #c2410c
//! color ink #1f2937
//! font heading "Fraunces"
//! font body "Inter"
//! tone "warm and plain, never selling"
//! say "handmade" "small batch"
//! avoid "cheap" "discount"
//! logo media/logo.png
//! ```
//!
//! `look` hands it to an agent with the document, and a check says, as
//! information that fails no row, where a title is set in a font or a color
//! the brand has not, and where a title or a caption says a word it avoids.
//! Nothing is changed by it: a title is the person's to set.

use crate::qc::{Finding, Severity};
use gauge_model::{Content, Param, Project, Rgba, TrackKind, Value};
use serde_json::{json, Value as Json};
use std::path::Path;

/// The file a project's brand is kept in, in the project's folder.
pub const FILE: &str = "brand.gaugebrand";

/// The first line of a brand file.
const HEADER: &str = "gauge-brand 1";

/// A project's brand, as its file says it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Brand {
    /// Each color by its name.
    colors: Vec<(String, Rgba)>,
    /// Each font by what it is for, such as `heading`, and its family.
    fonts: Vec<(String, String)>,
    /// How it speaks, in a line.
    tone: Option<String>,
    /// Words it uses, and words it keeps away from.
    say: Vec<String>,
    avoid: Vec<String>,
    /// Its mark: a picture of the project.
    logo: Option<String>,
}

fn hex(color: Rgba) -> String {
    format!("#{:02x}{:02x}{:02x}", color.r, color.g, color.b)
}

impl Brand {
    /// Read a brand file's text. What is wrong is said with its line.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text
            .lines()
            .enumerate()
            .map(|(index, line)| (index + 1, line.trim()))
            .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'));
        if !matches!(lines.next(), Some((_, HEADER))) {
            return Err(format!("`{FILE}` starts with `{HEADER}`"));
        }
        let mut brand = Self::default();
        for (number, line) in lines {
            let wrong = |what: String| format!("line {number} of `{FILE}`: {what}");
            let mut words = gauge_engine::recipe::words(line).map_err(wrong)?;
            let verb = words.remove(0);
            match (verb.as_str(), words.as_slice()) {
                ("color", [name, value]) => {
                    let color = Rgba::parse(value).ok_or_else(|| {
                        wrong(format!("`{value}` is not a color such as #c2410c"))
                    })?;
                    brand.colors.push((name.clone(), color));
                }
                ("font", [name, family]) if !family.trim().is_empty() => {
                    brand.fonts.push((name.clone(), family.trim().to_owned()));
                }
                ("tone", [tone]) if brand.tone.is_none() => brand.tone = Some(tone.clone()),
                ("say", [_, ..]) => brand.say.extend(words),
                ("avoid", [_, ..]) => brand.avoid.extend(words),
                ("logo", [logo]) if brand.logo.is_none() => brand.logo = Some(logo.clone()),
                ("color" | "font" | "tone" | "say" | "avoid" | "logo", _) => {
                    return Err(wrong(format!(
                        "`{verb}` is `color <name> #rrggbb`, `font <what it is for> \"<family>\"`, `tone \"<how it speaks>\"` once, `say \"<word>\" …`, `avoid \"<word>\" …`, or `logo <picture>` once"
                    )))
                }
                (other, _) => {
                    return Err(wrong(format!(
                        "`{other}` is not a brand file's word; it has `color`, `font`, `tone`, `say`, `avoid`, and `logo`"
                    )))
                }
            }
        }
        Ok(brand)
    }

    /// The brand of the project kept in `dir`: none where it has no brand
    /// file, and what is wrong with one that does not read.
    pub fn read(dir: &Path) -> Result<Option<Self>, String> {
        match std::fs::read_to_string(dir.join(FILE)) {
            Ok(text) => Self::parse(&text).map(Some),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(format!("cannot read `{FILE}`: {error}")),
        }
    }

    /// The brand as `look` hands it to an agent.
    pub fn json(&self) -> Json {
        let mut brand = json!({});
        if !self.colors.is_empty() {
            brand["colors"] = self
                .colors
                .iter()
                .map(|(name, color)| json!({"name": name, "color": hex(*color)}))
                .collect();
        }
        if !self.fonts.is_empty() {
            brand["fonts"] = self
                .fonts
                .iter()
                .map(|(name, family)| json!({"for": name, "font": family}))
                .collect();
        }
        if let Some(tone) = &self.tone {
            brand["tone"] = json!(tone);
        }
        if !self.say.is_empty() {
            brand["say"] = json!(self.say);
        }
        if !self.avoid.is_empty() {
            brand["avoid"] = json!(self.avoid);
        }
        if let Some(logo) = &self.logo {
            brand["logo"] = json!(logo);
        }
        brand
    }

    /// The word of `avoid` that `text` says, as a word of its own.
    fn avoided(&self, text: &str) -> Option<&str> {
        let text = text.to_lowercase();
        self.avoid.iter().map(String::as_str).find(|word| {
            let word = word.trim().to_lowercase();
            !word.is_empty()
                && text.match_indices(&word).any(|(at, found)| {
                    let letter =
                        |character: Option<char>| character.is_some_and(char::is_alphanumeric);
                    !letter(text[..at].chars().next_back())
                        && !letter(text[at + found.len()..].chars().next())
                })
        })
    }

    /// Where `project`'s titles and captions are not as the brand says.
    fn findings(&self, project: &Project) -> Vec<Finding> {
        let mut findings = Vec::new();
        for sequence in &project.sequences {
            let check_font = |findings: &mut Vec<Finding>,
                              id: &str,
                              font: &str,
                              start: gauge_model::Time,
                              end: gauge_model::Time| {
                if self.fonts.is_empty() || font.trim().is_empty() {
                    return;
                }
                let family = crate::text_lint::family_of(font);
                if !self.fonts.iter().any(|(_, brand)| {
                    crate::text_lint::family_of(brand).eq_ignore_ascii_case(family)
                }) {
                    findings.push(
                        Finding::new(
                            Severity::Info,
                            "brand.font",
                            Some(id),
                            format!(
                                "`{id}`: is set in {family}, and the brand's fonts are {}",
                                self.fonts
                                    .iter()
                                    .map(|(name, family)| format!("{family} ({name})"))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ),
                        )
                        .during(sequence, start, end),
                    );
                }
            };
            let check_color = |findings: &mut Vec<Finding>,
                               id: &str,
                               color: Rgba,
                               start: gauge_model::Time,
                               end: gauge_model::Time| {
                if self.colors.is_empty() {
                    return;
                }
                let same =
                    |brand: &Rgba| (brand.r, brand.g, brand.b) == (color.r, color.g, color.b);
                if !self.colors.iter().any(|(_, brand)| same(brand)) {
                    findings.push(
                        Finding::new(
                            Severity::Info,
                            "brand.color",
                            Some(id),
                            format!(
                                "`{id}`: is {}, and the brand's colors are {}",
                                hex(color),
                                self.colors
                                    .iter()
                                    .map(|(name, color)| format!("{} ({name})", hex(*color)))
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ),
                        )
                        .during(sequence, start, end),
                    );
                }
            };
            let check_words = |findings: &mut Vec<Finding>,
                               id: &str,
                               text: &str,
                               start: gauge_model::Time,
                               end: gauge_model::Time| {
                if let Some(word) = self.avoided(text) {
                    findings.push(
                        Finding::new(
                            Severity::Info,
                            "brand.word",
                            Some(id),
                            format!("`{id}`: says \"{word}\", which the brand avoids"),
                        )
                        .during(sequence, start, end),
                    );
                }
            };

            if let Some(world) = &sequence.world {
                if let Some(out) = &world.output {
                    for ov in out.overlays.iter().filter(|ov| ov.enabled) {
                        let start = gauge_model::Time::from_flicks(ov.start_flicks);
                        let end = gauge_model::Time::from_flicks(ov.end_flicks());
                        match ov.kind {
                            gauge_model::world::OverlayKind::Subtitle => {
                                if let Some(text) = ov.text.as_deref() {
                                    check_words(&mut findings, &ov.id, text, start, end);
                                }
                            }
                            gauge_model::world::OverlayKind::Title => {
                                if let Some(font) =
                                    ov.style.get("font").map(String::as_str).or_else(|| {
                                        match ov.params.get("font") {
                                            Some(Param::Static(Value::Text(f))) => Some(f.as_str()),
                                            _ => None,
                                        }
                                    })
                                {
                                    check_font(&mut findings, &ov.id, font, start, end);
                                }
                                if let Some(color) =
                                    ov.style.get("color").and_then(|s| Rgba::parse(s)).or_else(
                                        || match ov.params.get("color") {
                                            Some(Param::Static(Value::Color(c))) => Some(*c),
                                            _ => None,
                                        },
                                    )
                                {
                                    check_color(&mut findings, &ov.id, color, start, end);
                                }
                                if let Some(text) =
                                    ov.text.as_deref().or_else(|| match ov.params.get("text") {
                                        Some(Param::Static(Value::Text(t))) => Some(t.as_str()),
                                        _ => None,
                                    })
                                {
                                    check_words(&mut findings, &ov.id, text, start, end);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(phys) = &world.physics {
                    let seq_end = sequence.duration();
                    for dom in &phys.domains {
                        if let gauge_model::world::PhysicsDomainSpec::VisualText {
                            id,
                            text,
                            font,
                            color_rgb,
                            opacity,
                            enabled,
                            ..
                        } = dom
                            && *enabled
                            && *opacity > 0.0
                        {
                            if let Some(font) = font.as_deref() {
                                check_font(
                                    &mut findings,
                                    id,
                                    font,
                                    gauge_model::Time::ZERO,
                                    seq_end,
                                );
                            }
                            let color = Rgba {
                                r: (color_rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                                g: (color_rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                                b: (color_rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                                a: 255,
                            };
                            check_color(&mut findings, id, color, gauge_model::Time::ZERO, seq_end);
                            check_words(&mut findings, id, text, gauge_model::Time::ZERO, seq_end);
                        }
                    }
                }
            }

            for track in sequence.tracks.iter().filter(|track| track.enabled) {
                for clip in track.clips.iter().filter(|clip| clip.enabled) {
                    let id = clip.id.as_str();
                    let (start, end) = (clip.start, clip.end());
                    let text = match &clip.content {
                        Content::Caption { text } if track.kind == TrackKind::Subtitle => {
                            Some(text.as_str())
                        }
                        Content::Generator { fx, params, .. } if fx.as_str() == "title" => {
                            if let Some(Param::Static(Value::Text(font))) = params.get("font") {
                                check_font(&mut findings, id, font, start, end);
                            }
                            if let Some(Param::Static(Value::Color(color))) = params.get("color") {
                                check_color(&mut findings, id, *color, start, end);
                            }
                            match params.get("text") {
                                Some(Param::Static(Value::Text(text))) => Some(text.as_str()),
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    if let Some(text) = text {
                        check_words(&mut findings, id, text, start, end);
                    }
                }
            }
        }
        findings
    }
}

/// Where the titles and captions of `project`, kept in `dir`, are not as its
/// brand says: information, each on its clip. A project with no brand file
/// has none, and one whose file does not read is told so once.
pub(crate) fn findings(project: &Project, dir: &Path) -> Vec<Finding> {
    match Brand::read(dir) {
        Ok(Some(brand)) => brand.findings(project),
        Ok(None) => Vec::new(),
        Err(error) => vec![Finding::new(Severity::Info, "brand.unread", None, error)],
    }
}
