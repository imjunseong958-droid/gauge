//! Post-DAW JSON request/response runner for `gauge audio` and `gauge worker`:
//! 5-Atom physical sound graphs (`render_atomic`), 5-Atom vocal tract (`render_vocal`),
//! closed-loop bowed string (`render_bowed`), 3D BVH/ARC room spatialization, and
//! perceptual ERB WAV analysis (`analyze_wav`).

use crate::atlas::extract_fingerprint;
use crate::atomic::{AtomicGraphSpec, CompiledAtomicGraph};
use crate::foley::encode_wav_stereo_48k;
use crate::fx::KWeighting;
use crate::source::read_wav_pcm16_stereo_48k;
use crate::spatial::{solve_room_transfer, spatialize_in_room_3band};
use crate::{CHANNELS, RATE};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// Axis-aligned acoustic wall/obstacle slab used by [`SpatialRoomSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticWallSpec {
    pub center: [f64; 3],
    pub half_extents: [f64; 3],
    #[serde(default = "default_concrete_mat")]
    pub material: String,
}

fn default_concrete_mat() -> String {
    "concrete".to_owned()
}

/// Optional 3D BVH/ARC room spatialization stage bound directly to a 5-Atom physical render.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialRoomSpec {
    pub emitter: gauge_geom::acoustics::AcousticEmitter,
    #[serde(default)]
    pub listener: gauge_geom::acoustics::AcousticListener,
    #[serde(default)]
    pub walls: Vec<AcousticWallSpec>,
    #[serde(default)]
    pub room_size: Option<[f64; 3]>,
    #[serde(default = "default_concrete_mat")]
    pub room_material: String,
}

/// Post-DAW physical audio & perceptual analysis request executed by [`run_studio_request`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum AudioStudioRequest {
    /// Extract 24-band ERB perceptual fingerprint, loudness, and optional mix masking overlap
    /// from any rendered or recorded `.wav` file.
    AnalyzeWav {
        wav_path: String,
        #[serde(default)]
        backing_wav: Option<String>,
    },
    /// Compile and render an arbitrary 5-Atom physical sound graph ([`AtomicGraphSpec`]) with
    /// zero named instrument/plugin classes, optional 3D room spatialization, and ERB analysis.
    RenderAtomic {
        graph: Box<AtomicGraphSpec>,
        duration_sec: f64,
        #[serde(default)]
        spatial: Option<Box<SpatialRoomSpec>>,
        #[serde(default)]
        input_wav: Option<String>,
        #[serde(default)]
        input_flow_source_id: usize,
        #[serde(default = "default_reamp_gain")]
        input_gain: f64,
        #[serde(alias = "output_wav")]
        out: String,
    },
    /// Synthesize a 5-Atom Ishizaka–Flanagan 2-mass vocal fold + power-normalized Kelly–Lochbaum
    /// vocal-tract vowel phrase (`"a"|"i"|"u"|"e"|"o"` sequence) with optional 3D BTM room.
    RenderVocal {
        #[serde(default = "default_vocal_f0")]
        f0_hz: f64,
        #[serde(default = "default_vocal_p_lung")]
        p_lung: f64,
        /// Sequence of `(vowel_name, duration_sec)` segments (defaults to `/a/`).
        #[serde(default)]
        vowels: Vec<(String, f64)>,
        #[serde(default)]
        spatial: Option<Box<SpatialRoomSpec>>,
        #[serde(alias = "output_wav")]
        out: String,
    },
    /// Synthesize a closed-loop Schelleng-controlled bowed string phrase with optional
    /// 3D BTM room spatialization.
    RenderBowed {
        config: crate::atomic::ClosedLoopBowedConfig,
        #[serde(default = "default_bow_duration")]
        duration_sec: f64,
        #[serde(default)]
        spatial: Option<Box<SpatialRoomSpec>>,
        #[serde(alias = "output_wav")]
        out: String,
    },
}

fn default_reamp_gain() -> f64 {
    1.0
}
fn default_vocal_f0() -> f64 {
    130.0
}
fn default_vocal_p_lung() -> f64 {
    1200.0
}
fn default_bow_duration() -> f64 {
    1.0
}

impl AudioStudioRequest {
    /// Every filesystem path this request writes, resolved relative to `base_dir` for write guards.
    pub fn output_paths(&self, base_dir: &Path) -> Vec<PathBuf> {
        match self {
            Self::RenderAtomic { out, .. }
            | Self::RenderVocal { out, .. }
            | Self::RenderBowed { out, .. } => vec![resolve_path(base_dir, out)],
            Self::AnalyzeWav { .. } => Vec::new(),
        }
    }
}

pub(crate) fn measure_peak_db(pcm: &[f32]) -> f64 {
    let peak = pcm
        .iter()
        .map(|s| f64::from(s.abs()))
        .fold(0.0f64, f64::max);
    if peak > 1e-10 {
        (20.0 * peak.log10()).clamp(-96.0, 24.0)
    } else {
        -96.0
    }
}

pub(crate) fn measure_k_weighted_lufs(pcm: &[f32]) -> f64 {
    let frames = pcm.len() / CHANNELS;
    if frames == 0 {
        return -70.0;
    }
    let mut filters = [KWeighting::new(RATE); CHANNELS];
    let mut squares = 0.0;
    for frame in pcm.as_chunks::<CHANNELS>().0 {
        for (filter, sample) in filters.iter_mut().zip(frame) {
            let weighted = filter.process(f64::from(*sample));
            squares += weighted * weighted;
        }
    }
    let z = squares / (frames as f64);
    if z > 1e-12 {
        (-0.691 + 10.0 * z.log10()).clamp(-70.0, 0.0)
    } else {
        -70.0
    }
}

/// Execute an [`AudioStudioRequest`] resolving relative paths against `base_dir`.
pub fn run_studio_request(req: &AudioStudioRequest, base_dir: &Path) -> Result<Value, String> {
    match req {
        AudioStudioRequest::AnalyzeWav {
            wav_path,
            backing_wav,
        } => {
            let path = resolve_path(base_dir, wav_path);
            let pcm = read_wav_pcm16_stereo_48k(&path)?;
            let fp = extract_fingerprint(&pcm);
            let peak_db = measure_peak_db(&pcm);
            let lufs_est = measure_k_weighted_lufs(&pcm);
            let masking_overlap = match backing_wav {
                Some(bp) => {
                    let back = read_wav_pcm16_stereo_48k(&resolve_path(base_dir, bp))?;
                    let back_fp = extract_fingerprint(&back);
                    Some(fp.erb_masking_overlap(&back_fp.erb_spectrum))
                }
                None => None,
            };
            Ok(json!({
                "op": "analyze_wav",
                "wav_path": path.to_string_lossy(),
                "duration_sec": (pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "rms_db": fp.rms_db,
                "peak_db": peak_db,
                "lufs_est": lufs_est,
                "masking_overlap": masking_overlap,
                "fingerprint": fp,
            }))
        }
        AudioStudioRequest::RenderAtomic {
            graph,
            duration_sec,
            spatial,
            input_wav,
            input_flow_source_id,
            input_gain,
            out,
        } => {
            let mut compiled = CompiledAtomicGraph::compile(graph)?;
            let stats = compiled.compiler_stats().clone();
            let mut pcm = if let Some(in_wav) = input_wav {
                let stereo = read_wav_pcm16_stereo_48k(&resolve_path(base_dir, in_wav))?;
                let frames = stereo.len() / CHANNELS;
                let mono: Vec<f64> = (0..frames)
                    .map(|i| {
                        0.5 * (f64::from(stereo[i * CHANNELS])
                            + f64::from(stereo[i * CHANNELS + 1]))
                    })
                    .collect();
                let mut out_buf = vec![0.0f32; frames * CHANNELS];
                compiled.render_block_reamp(
                    &mono,
                    *input_flow_source_id,
                    *input_gain,
                    &mut out_buf,
                );
                out_buf
            } else {
                let frames = ((duration_sec.clamp(0.01, 600.0)) * f64::from(RATE)).round() as usize;
                let mut out_buf = vec![0.0f32; frames * CHANNELS];
                compiled.render_block(frames, &mut out_buf);
                out_buf
            };
            let (final_pcm, transfer) = if let Some(room) = spatial {
                let tr = solve_studio_room_transfer(
                    &room.walls,
                    room.room_size,
                    &room.room_material,
                    &room.emitter,
                    &room.listener,
                );
                let wet = spatialize_in_room_3band(
                    &pcm,
                    room.room_size,
                    &room.room_material,
                    &room.emitter,
                    &room.listener,
                    &tr,
                );
                (wet, Some(tr))
            } else {
                (std::mem::take(&mut pcm), None)
            };
            let out_path = resolve_path(base_dir, out);
            write_wav_file(&out_path, &final_pcm)?;
            let fp = extract_fingerprint(&final_pcm);
            let true_peak_db = measure_peak_db(&final_pcm);
            let lufs_est = measure_k_weighted_lufs(&final_pcm);
            Ok(json!({
                "op": "render_atomic",
                "out": out_path.to_string_lossy(),
                "duration_sec": (final_pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "rms_db": fp.rms_db,
                "true_peak_db": true_peak_db,
                "lufs_est": lufs_est,
                "transfer": transfer,
                "compiler": {
                    "islands": stats.num_islands,
                    "free_nodes": stats.total_free_nodes,
                    "eliminated_leaves": stats.eliminated_leaf_nodes,
                    "eliminated_modals": stats.eliminated_modal_nodes,
                    "max_core_dim": stats.max_core_dim,
                    "sum_core_dim": stats.sum_core_dim,
                },
                "max_nl_residual": compiled.net.max_nl_residual,
                "fingerprint": fp,
            }))
        }
        AudioStudioRequest::RenderVocal {
            f0_hz,
            p_lung,
            vowels,
            spatial,
            out,
        } => {
            use crate::atomic::{CardinalVowel, VocalTractSynthesizer};
            let parse_v = |s: &str| match s.trim().to_ascii_lowercase().as_str() {
                "i" | "/i/" => CardinalVowel::I,
                "u" | "/u/" => CardinalVowel::U,
                "e" | "/e/" => CardinalVowel::E,
                "o" | "/o/" => CardinalVowel::O,
                _ => CardinalVowel::A,
            };
            let segs: Vec<(CardinalVowel, f64)> = if vowels.is_empty() {
                vec![(CardinalVowel::A, 0.5)]
            } else {
                vowels
                    .iter()
                    .map(|(v, d)| (parse_v(v), d.clamp(0.05, 10.0)))
                    .collect()
            };
            let mut synth = VocalTractSynthesizer::new(segs[0].0, *f0_hz, *p_lung);
            let sr = f64::from(RATE);
            let dt = 1.0 / sr;
            let mut mono = Vec::new();
            for (i, &(v, dur)) in segs.iter().enumerate() {
                let n = ((dur * sr).round() as usize).max(1);
                for k in 0..n {
                    if i > 0 {
                        synth.morph_vowel(segs[i - 1].0, v, k as f64 / n as f64);
                    }
                    mono.push(synth.step_sample(dt));
                }
            }
            let peak = mono.iter().map(|s| s.abs()).fold(1e-6_f64, f64::max);
            let mut pcm = Vec::with_capacity(mono.len() * CHANNELS);
            for s in mono {
                let y = (0.65 * s / peak) as f32;
                pcm.push(y);
                pcm.push(y);
            }
            let final_pcm = if let Some(room) = spatial {
                spatialize_studio_room(&pcm, room)
            } else {
                pcm
            };
            let out_path = resolve_path(base_dir, out);
            write_wav_file(&out_path, &final_pcm)?;
            let fp = extract_fingerprint(&final_pcm);
            Ok(json!({
                "op": "render_vocal",
                "out": out_path.to_string_lossy(),
                "duration_sec": (final_pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "rms_db": fp.rms_db,
                "fingerprint": fp,
            }))
        }
        AudioStudioRequest::RenderBowed {
            config,
            duration_sec,
            spatial,
            out,
        } => {
            let n_samples = ((duration_sec.clamp(0.1, 30.0)) * f64::from(RATE)).round() as usize;
            let res = crate::atomic::synthesize_closed_loop_bowed(config, n_samples);
            let peak = res.samples.iter().map(|s| s.abs()).fold(1e-6_f64, f64::max);
            let mut pcm = Vec::with_capacity(res.samples.len() * CHANNELS);
            for s in res.samples {
                let y = (0.65 * s / peak) as f32;
                pcm.push(y);
                pcm.push(y);
            }
            let final_pcm = if let Some(room) = spatial {
                spatialize_studio_room(&pcm, room)
            } else {
                pcm
            };
            let out_path = resolve_path(base_dir, out);
            write_wav_file(&out_path, &final_pcm)?;
            let fp = extract_fingerprint(&final_pcm);
            Ok(json!({
                "op": "render_bowed",
                "out": out_path.to_string_lossy(),
                "duration_sec": (final_pcm.len() / CHANNELS) as f64 / f64::from(RATE),
                "final_f_normal": res.final_f_normal,
                "steady_harmonicity": res.steady_harmonicity,
                "pitch_error_cents": res.pitch_error_cents,
                "fingerprint": fp,
            }))
        }
    }
}

#[derive(Default)]
struct StudioAcousticMesh {
    positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    normals: Vec<[f64; 3]>,
    materials: Vec<gauge_geom::acoustics::AcousticMaterial>,
}

impl StudioAcousticMesh {
    fn append_aabb_box(
        &mut self,
        center: [f64; 3],
        half: [f64; 3],
        inward: bool,
        mat: gauge_geom::acoustics::AcousticMaterial,
    ) {
        let base = self.positions.len() as u32;
        let [cx, cy, cz] = center;
        let [hx, hy, hz] = [
            half[0].abs().max(1e-3),
            half[1].abs().max(1e-3),
            half[2].abs().max(1e-3),
        ];
        self.positions.extend_from_slice(&[
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ]);
        let s = if inward { -1.0 } else { 1.0 };
        let faces: [([u32; 3], [u32; 3], [f64; 3]); 6] = [
            ([0, 1, 2], [0, 2, 3], [0.0, 0.0, -s]),
            ([4, 6, 5], [4, 7, 6], [0.0, 0.0, s]),
            ([0, 3, 7], [0, 7, 4], [-s, 0.0, 0.0]),
            ([1, 5, 6], [1, 6, 2], [s, 0.0, 0.0]),
            ([0, 4, 5], [0, 5, 1], [0.0, -s, 0.0]),
            ([3, 2, 6], [3, 6, 7], [0.0, s, 0.0]),
        ];
        for (t0, t1, n) in faces {
            self.triangles
                .push([base + t0[0], base + t0[1], base + t0[2]]);
            self.triangles
                .push([base + t1[0], base + t1[1], base + t1[2]]);
            self.normals.push(n);
            self.normals.push(n);
            self.materials.push(mat);
            self.materials.push(mat);
        }
    }
}

fn build_studio_acoustic_mesh(
    walls: &[AcousticWallSpec],
    room_size: Option<[f64; 3]>,
    room_material: &str,
) -> StudioAcousticMesh {
    let mut mesh = StudioAcousticMesh::default();
    if let Some([sx, sy, sz]) = room_size
        && sx > 0.1
        && sy > 0.1
        && sz > 0.1
    {
        let mat = gauge_geom::acoustics::AcousticMaterial::from_name(room_material);
        mesh.append_aabb_box([0.0, 0.0, 0.0], [sx * 0.5, sy * 0.5, sz * 0.5], true, mat);
    }
    for w in walls {
        let mat = gauge_geom::acoustics::AcousticMaterial::from_name(&w.material);
        mesh.append_aabb_box(w.center, w.half_extents, false, mat);
    }
    mesh
}

fn solve_studio_room_transfer(
    walls: &[AcousticWallSpec],
    room_size: Option<[f64; 3]>,
    room_material: &str,
    emitter: &gauge_geom::acoustics::AcousticEmitter,
    listener: &gauge_geom::acoustics::AcousticListener,
) -> gauge_geom::acoustics::AcousticTransfer {
    let mesh = build_studio_acoustic_mesh(walls, room_size, room_material);
    let bvh = gauge_geom::bvh::TriangleBvh::build(&mesh.positions, &mesh.triangles);
    let edges = gauge_geom::acoustics::extract_diffracting_edges(
        &mesh.positions,
        &mesh.triangles,
        &mesh.normals,
    );
    let mut scene = gauge_geom::acoustics::AcousticScene::new(&bvh, &mesh.normals);
    if !mesh.materials.is_empty() {
        scene.tri_materials = Some(&mesh.materials);
    }
    if !edges.is_empty() {
        scene.diffracting_edges = Some(&edges);
    }
    solve_room_transfer(&scene, emitter, listener)
}

fn spatialize_studio_room(pcm: &[f32], room: &SpatialRoomSpec) -> Vec<f32> {
    let transfer = solve_studio_room_transfer(
        &room.walls,
        room.room_size,
        &room.room_material,
        &room.emitter,
        &room.listener,
    );
    spatialize_in_room_3band(
        pcm,
        room.room_size,
        &room.room_material,
        &room.emitter,
        &room.listener,
        &transfer,
    )
}

fn resolve_path(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

fn write_wav_file(path: &Path, stereo_48k: &[f32]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("creating parent dir {}: {e}", parent.display()))?;
    }
    fs::write(path, encode_wav_stereo_48k(stereo_48k))
        .map_err(|e| format!("writing WAV {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_post_daw_atomic_and_analysis_pipeline_end_to_end() {
        let dir =
            std::env::temp_dir().join(format!("gauge_post_daw_studio_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let graph = crate::atomic::atomic_snare_spec(185.0, 1.35, 1.0, 0.25, 5.0);
        let atomic_res = run_studio_request(
            &AudioStudioRequest::RenderAtomic {
                graph: Box::new(graph),
                duration_sec: 0.35,
                spatial: Some(Box::new(SpatialRoomSpec {
                    emitter: gauge_geom::acoustics::AcousticEmitter::new(
                        "snare",
                        [0.0, 1.2, -2.5],
                        [0.0; 3],
                    ),
                    listener: gauge_geom::acoustics::AcousticListener::default(),
                    walls: Vec::new(),
                    room_size: Some([10.0, 4.5, 12.0]),
                    room_material: "wood".to_owned(),
                })),
                input_wav: None,
                input_flow_source_id: 0,
                input_gain: 1.0,
                out: "atomic_snare.wav".to_owned(),
            },
            &dir,
        )
        .expect("render_atomic succeeds");
        assert!(dir.join("atomic_snare.wav").is_file());
        assert!(atomic_res["rms_db"].as_f64().unwrap() > -60.0);

        let analyzed = run_studio_request(
            &AudioStudioRequest::AnalyzeWav {
                wav_path: "atomic_snare.wav".to_owned(),
                backing_wav: Some("atomic_snare.wav".to_owned()),
            },
            &dir,
        )
        .expect("analyze_wav succeeds");
        assert!(analyzed["masking_overlap"].as_f64().unwrap() > 0.5);

        let _ = fs::remove_dir_all(&dir);
    }
}
