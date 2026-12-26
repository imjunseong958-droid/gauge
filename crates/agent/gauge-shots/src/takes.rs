//! A shot's takes held to its guide, to choose among them by.
//!
//! A line that says where a clip goes (`moves=<clip>`) says what the shot's
//! subject is and where it should be on each frame. A take is read against
//! that with no model ([`gauge_engine::analysis::placed`]): the subject is looked for
//! in the take's own picture where the guide's sequence has the clip, and
//! followed, and `overlap` says how much of where it is and where it was
//! asked for is the same, from 0 to 1.
//!
//! The editor's graph shows this beside each take and an agent's `look`
//! reads it (`takes`), from the one reading here. It is the place alone: how
//! a take's depth holds wants the depth read back by a model first, which
//! is an agent's `look` with `held`.

use crate::ShotError;
use gauge_draw::Image;
use gauge_engine::recipe::takes::Take;
use gauge_engine::recipe::{Recipe, Step};
use gauge_model::Project;
use serde::{Deserialize, Deserializer, Serialize};
use std::path::Path;

/// What a shot's takes are held to: the sequence its guide is drawn from,
/// and the clips of it that are its subjects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Guide {
    pub sequence: String,
    pub clips: Vec<String>,
}

/// What the takes of media `id` are held to, by its steps: the clips its
/// last `generate` step names with `moves=`, in the sequence that holds
/// them. Steps that name none have nothing to hold a take to, and are
/// refused with that said.
pub fn guide(project: &Project, id: &str) -> Result<Guide, ShotError> {
    let text = crate::graph::written(project, id)?;
    let recipe = Recipe::parse(&text).map_err(ShotError::from)?;
    let clips = recipe
        .steps
        .iter()
        .rev()
        .find_map(|step| match step {
            Step::Generate(ask) => Some(ask.moves.clone()),
            _ => None,
        })
        .unwrap_or_default();
    let first = clips.first().ok_or_else(|| {
        "the shot's model is not told where anything goes (`moves=<clip>`), so nothing says which clip is the shot's subject: wire a clip's way into the model, and its takes are held to it".to_owned()
    })?;
    if let Some(sequence) = project.sequences.iter().find(|seq| {
        seq.world.as_ref().is_some_and(|w| {
            w.physics.as_ref().is_some_and(|p| {
                p.domains.iter().any(|d| d.id() == first.as_str())
                    || p.media_sources.iter().any(|m| m.id == *first)
            }) || w
                .output
                .as_ref()
                .is_some_and(|o| o.overlays.iter().any(|ov| ov.id == *first))
        })
    }) {
        return Ok(Guide {
            sequence: sequence.id.to_string(),
            clips,
        });
    }
    let at = project
        .locate(first)
        .ok_or_else(|| ShotError::NoClip(project.no_clip(first)))?;
    Ok(Guide {
        sequence: project.sequences[at.sequence].id.to_string(),
        clips,
    })
}

/// A number that was written as `null` because it was not finite, read back as NaN so
/// that it writes as `null` again.
fn number<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or(f64::NAN))
}

/// One subject of a guide as a take has it: how much of where the take has it and where
/// the guide asked for it is the same (`overlap`, 0 to 1), how far off its middle is in
/// frame heights and how large it is beside the guide's, and on how many of the frames
/// the guide shows it (`shown`) it was followed (`frames`). A subject the take has
/// nothing of is 0 with why (`note`), and says none of the rest.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClipReading {
    pub clip: String,
    #[serde(deserialize_with = "number")]
    pub overlap: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub off: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frames: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shown: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Temporal flicker (`E_flicker`) and edge-alignment (`E_chamfer`) consistency metrics for an
/// AI-rendered take evaluated on GPU (optical flow + Jump-Flood Chamfer EDT) with CPU fallback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ConsistencyScore {
    /// Mean occlusion-masked optical-flow photometric flicker energy in `[0, 1]` (0 = rock-steady).
    pub flicker: f64,
    /// Mean normalized symmetric Chamfer edge distance to guide frames in `[0, 1]` (0 = exact).
    pub chamfer: f64,
    /// Combined consistency score in `(0, 1]` (`exp(-4 * flicker) * exp(-8 * chamfer)`).
    pub score: f64,
}

/// One take held to its guide: its number, file and whether the media is it; each
/// subject's reading; `overlap`, the mean of theirs, to four places; and optional GPU
/// photometric flicker / Chamfer edge-alignment consistency scores.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Reading {
    pub take: u32,
    pub path: String,
    pub chosen: bool,
    #[serde(deserialize_with = "number")]
    pub overlap: f64,
    pub clips: Vec<ClipReading>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flicker: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chamfer: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub consistency: Option<f64>,
}

/// One take of media `id` held to `guide`: for each subject where the take
/// has it beside where it was asked for, and `overlap` at the top, the mean
/// of theirs. A subject the take has nothing of is 0, and says so (`note`).
/// `project` has its media paths resolved.
pub fn read(project: &Project, directory: &Path, id: &str, take: &Take, guide: &Guide) -> Reading {
    let rate = project
        .media(id)
        .map_or(24, |media| media.rate.fps().round().max(1.0) as u32);
    let file = directory.join(&take.stored);
    let catalog = gauge_model::Catalog::builtin();
    let mut sum = 0.0;
    let clips: Vec<ClipReading> = guide
        .clips
        .iter()
        .map(|clip| {
            match gauge_engine::analysis::placed::placed_with_catalog(
                project,
                catalog,
                Some(&guide.sequence),
                clip,
                &file,
                rate,
            ) {
                Ok(placed) => {
                    sum += placed.overlap;
                    ClipReading {
                        clip: clip.clone(),
                        overlap: placed.overlap,
                        off: Some(placed.off),
                        size: Some(placed.size),
                        frames: Some(placed.frames),
                        shown: Some(placed.shown),
                        note: None,
                    }
                }
                Err(error) => ClipReading {
                    clip: clip.clone(),
                    note: Some(error.to_string()),
                    ..ClipReading::default()
                },
            }
        })
        .collect();
    let overlap = ((sum / guide.clips.len().max(1) as f64) * 1e4).round() / 1e4;
    Reading {
        take: take.number,
        path: take.stored.clone(),
        chosen: take.chosen,
        overlap,
        clips,
        flicker: None,
        chamfer: None,
        consistency: None,
    }
}

/// Evaluate temporal photometric flicker (`E_flicker`, optical-flow compensated) and guide edge
/// alignment (`E_chamfer`, symmetric Sobel + Jump-Flood EDT) across a sequence of `take_frames`
/// and optional `guide_frames`. Uses GPU optical flow + JFA Chamfer when available, with an exact
/// CPU fallback when no GPU is present.
pub fn score_consistency(
    take_frames: &[Image],
    guide_frames: &[Image],
    edge_threshold: f32,
) -> ConsistencyScore {
    let threshold = edge_threshold.clamp(0.02, 0.9);
    let gpu = gauge_gpu::shared();

    let flicker = if take_frames.len() >= 2 {
        let mut sum = 0.0;
        let mut count = 0usize;
        for pair in take_frames.windows(2) {
            let err = gpu
                .and_then(|g| g.score_flow_flicker(&pair[0], &pair[1]))
                .unwrap_or_else(|| cpu_flicker_fallback(&pair[0], &pair[1]));
            sum += err;
            count += 1;
        }
        if count > 0 {
            sum / count as f64
        } else {
            0.0
        }
    } else {
        0.0
    };

    let chamfer = if !take_frames.is_empty() && !guide_frames.is_empty() {
        let pairs = take_frames.len().min(guide_frames.len());
        let mut sum = 0.0;
        for i in 0..pairs {
            let err = gpu
                .and_then(|g| g.score_chamfer_edges(&take_frames[i], &guide_frames[i], threshold))
                .unwrap_or_else(|| {
                    cpu_chamfer_fallback(&take_frames[i], &guide_frames[i], threshold)
                });
            sum += err;
        }
        sum / pairs as f64
    } else {
        0.0
    };

    let score = ((-4.0 * flicker).exp() * (-8.0 * chamfer).exp()).clamp(0.0, 1.0);
    ConsistencyScore {
        flicker,
        chamfer,
        score,
    }
}

fn luma_px(px: &[f32]) -> f32 {
    0.2126 * px[0].clamp(0.0, 1.0) + 0.7152 * px[1].clamp(0.0, 1.0) + 0.0722 * px[2].clamp(0.0, 1.0)
}

fn cpu_flicker_fallback(a: &Image, b: &Image) -> f64 {
    if (a.w, a.h) != (b.w, b.h) || a.w == 0 || a.h == 0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let n = a.w * a.h;
    for (pa, pb) in a.px.as_chunks::<4>().0.iter().zip(b.px.as_chunks::<4>().0) {
        sum += f64::from((luma_px(pa) - luma_px(pb)).abs());
    }
    sum / n as f64
}

fn cpu_sobel_edges(img: &Image, threshold: f32) -> Vec<(usize, usize)> {
    let (w, h) = (img.w, img.h);
    let mut edges = Vec::new();
    let at = |x: usize, y: usize| luma_px(&img.px[(y * w + x) * 4..(y * w + x) * 4 + 4]);
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let gx = (at(xp, ym) + 2.0 * at(xp, y) + at(xp, yp))
                - (at(xm, ym) + 2.0 * at(xm, y) + at(xm, yp));
            let gy = (at(xm, yp) + 2.0 * at(x, yp) + at(xp, yp))
                - (at(xm, ym) + 2.0 * at(x, ym) + at(xp, ym));
            if gx.hypot(gy) * 0.25 >= threshold {
                edges.push((x, y));
            }
        }
    }
    edges
}

fn cpu_chamfer_fallback(take: &Image, guide: &Image, threshold: f32) -> f64 {
    if (take.w, take.h) != (guide.w, guide.h) || take.w == 0 || take.h == 0 {
        return 0.0;
    }
    let et = cpu_sobel_edges(take, threshold);
    let eg = cpu_sobel_edges(guide, threshold);
    if et.is_empty() || eg.is_empty() {
        return 0.0;
    }
    let diag = (take.w as f64).hypot(take.h as f64).max(1.0);
    let dir = |src: &[(usize, usize)], dst: &[(usize, usize)]| -> f64 {
        let mut sum = 0.0;
        for &(x, y) in src {
            let mut best = f64::INFINITY;
            for &(dx, dy) in dst {
                let d = ((x as f64 - dx as f64).powi(2) + (y as f64 - dy as f64).powi(2)).sqrt();
                if d < best {
                    best = d;
                }
            }
            sum += best;
        }
        sum / (src.len() as f64 * diag)
    };
    0.5 * (dir(&et, &eg) + dir(&eg, &et))
}

/// The takes of media `id`, in the order they were made.
pub fn takes(project: &Project, directory: &Path, id: &str) -> Result<Vec<Take>, ShotError> {
    let media = project
        .media(id)
        .ok_or_else(|| ShotError::NoMedia(id.to_owned()))?;
    gauge_engine::recipe::takes(project, directory, media).map_err(ShotError::from)
}

/// The recipe of media `id` as its take `take` was made from it: its text as that making
/// read it, each seed as that take had it, so a making of it is that take's again where
/// the model gives the same file for the same seed. Nothing is written.
///
/// What a take was made from beside its recipe, the sequences its guides were drawn from
/// and its signals, is the project's, and comes back by undoing in the project, not here.
pub fn restored(
    project: &Project,
    directory: &Path,
    id: &str,
    take: u32,
) -> Result<String, ShotError> {
    let media = project
        .media(id)
        .ok_or_else(|| ShotError::NoMedia(id.to_owned()))?;
    crate::graph::written(project, id)?;
    let kept = gauge_engine::recipe::takes::kept(directory, media, take).ok_or_else(|| {
        format!("take {take} keeps nothing of the steps it was made from: a take made before takes kept theirs, or one whose working folder is gone, has only what it is")
    })?;
    Ok(kept.recipe)
}

/// What a shot's readings say together: the sequence and the clips they are of, the take
/// that holds its guide best (`null` where fewer than two were read or none holds it at
/// all), and what `overlap` means.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Summary {
    pub sequence: String,
    pub clips: Vec<String>,
    pub best: Option<u32>,
    pub says: String,
}

/// What the readings say together: the sequence and the clips they are of,
/// and which take holds its guide best, where more than one was read.
pub fn summary(guide: &Guide, readings: &[Reading]) -> Summary {
    let best = readings
        .iter()
        // A mean that is not a number holds nothing.
        .filter(|reading| reading.overlap.is_finite() && reading.overlap > 0.0)
        .max_by(|a, b| a.overlap.total_cmp(&b.overlap))
        .filter(|_| readings.len() > 1)
        .map(|reading| reading.take);
    Summary {
        sequence: guide.sequence.clone(),
        clips: guide.clips.clone(),
        best,
        says: "`overlap` is how much of where a take has the subject and where its guide asked for it is the same, as a mean over every frame the guide shows it on: 1 where it is where and as large as asked on every frame, 0 where the take has none of it. Where it was followed on few of the frames shown, it says little.".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_scene(w: usize, h: usize, cx: f32, cy: f32, gain: f32) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let bg = 0.15 + 0.08 * ((x as f32 * 0.12).sin() * (y as f32 * 0.12).cos() + 1.0);
                let in_box = (x as f32 - cx).abs() <= 18.0 && (y as f32 - cy).abs() <= 18.0;
                let v = (if in_box { 0.85 } else { bg } * gain).clamp(0.0, 1.0);
                let at = (y * w + x) * 4;
                img.px[at..at + 4].copy_from_slice(&[v, v * 0.9, v * 0.8, 1.0]);
            }
        }
        img
    }

    #[test]
    fn wave7_gpu_flow_flicker_and_chamfer_edge_consistency_scoring() {
        let (w, h) = (128usize, 96usize);
        let guide: Vec<Image> = (0..4)
            .map(|i| box_scene(w, h, 48.0 + i as f32 * 2.0, 48.0, 1.0))
            .collect();
        let steady_take = guide.clone();
        let flickery_take: Vec<Image> = (0..4)
            .map(|i| {
                let gain = if i % 2 == 0 { 1.0 } else { 0.55 };
                box_scene(w, h, 48.0 + i as f32 * 2.0, 48.0, gain)
            })
            .collect();
        let shifted_take: Vec<Image> = (0..4)
            .map(|i| box_scene(w, h, 64.0 + i as f32 * 2.0, 48.0, 1.0))
            .collect();

        let s_steady = score_consistency(&steady_take, &guide, 0.18);
        let s_flicker = score_consistency(&flickery_take, &guide, 0.18);
        let s_shifted = score_consistency(&shifted_take, &guide, 0.18);

        assert!(
            s_steady.flicker < 0.04,
            "steady moving take had excessive flicker: {s_steady:?}"
        );
        assert!(
            s_flicker.flicker > s_steady.flicker * 3.0 + 0.08,
            "flickery take not distinguished from steady: flicker={s_flicker:?} vs steady={s_steady:?}"
        );
        assert!(
            s_steady.chamfer < 1e-4,
            "identical guide/take edges had non-zero Chamfer: {s_steady:?}"
        );
        assert!(
            s_shifted.chamfer > 0.04,
            "16px shifted take not penalized by Chamfer EDT: {s_shifted:?}"
        );
        assert!(s_steady.score > s_flicker.score);
        assert!(s_steady.score > s_shifted.score);

        // Verify GPU JFA Chamfer matches exact CPU brute-force Chamfer closely when GPU is active.
        if let Some(gpu) = gauge_gpu::shared() {
            let gpu_c = gpu
                .score_chamfer_edges(&shifted_take[0], &guide[0], 0.18)
                .expect("gpu chamfer");
            let cpu_c = cpu_chamfer_fallback(&shifted_take[0], &guide[0], 0.18);
            assert!(
                (gpu_c - cpu_c).abs() < 0.015,
                "GPU JFA Chamfer ({gpu_c:.5}) drifted from CPU exact EDT ({cpu_c:.5})"
            );
        }
    }
}
