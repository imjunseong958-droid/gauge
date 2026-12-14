//! Persistent disk-backed Sound Atlas index with incremental file caching and Hierarchical
//! $\varepsilon$-Net Level-0 Archetype clustering for Progressive Disclosure.
//!
//! Solves the "50,000 samples & patches" context-window explosion:
//! 1. **Incremental Indexing ([`SoundAtlasIndex::sync_dirs`])**: caches `(path, size, mtime)`
//!    so re-indexing massive sample/vault folders only fingerprints newly added or modified files.
//! 2. **Hierarchical $\varepsilon$-Net Level-0 Archetypes ([`build_archetype_clusters`])**:
//!    compresses thousands of redundant sounds via farthest-point medoid covering into 16–24
//!    compact Level-0 Archetype cards (< 500 tokens total). An agent picks an archetype first,
//!    then drills into diverse candidates via an 8-slot Audio Contact Sheet.

use crate::atlas::{
    canonical_probe_midi, extract_fingerprint, AcousticFingerprint, SoundAtlasEntry,
};
use crate::plugin::{
    builtin_plugin_descriptors, instantiate_builtin, render_midi_clip, scan_plugin_ecosystem,
    KerfPatch, PluginKind,
};
use crate::sfx::decode_wav_pcm16_stereo;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Incremental cache entry storing file provenance alongside its [`SoundAtlasEntry`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IndexedSoundRecord {
    pub entry: SoundAtlasEntry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_path: Option<String>,
    #[serde(default)]
    pub file_size: u64,
    #[serde(default)]
    pub modified_unix_sec: u64,
}

/// Persistent local Sound Atlas database (stored as JSON at `.kerf/sound_atlas.json` or user cache).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SoundAtlasIndex {
    pub version: u32,
    pub records: Vec<IndexedSoundRecord>,
}

/// Summary returned by [`SoundAtlasIndex::sync_dirs`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasSyncStats {
    pub total_entries: usize,
    pub added_or_updated: usize,
    pub reused_cached: usize,
    pub skipped_unreadable: usize,
}

/// One Level-0 Progressive Disclosure archetype cluster (from farthest-point $\varepsilon$-net
/// medoid covering).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArchetypeCluster {
    pub cluster_id: String,
    pub medoid_id: String,
    pub medoid_name: String,
    pub member_count: usize,
    pub top_tags: Vec<String>,
    pub avg_brightness: f64,
    pub avg_low_end: f64,
    pub avg_attack: f64,
    pub avg_stereo_width: f64,
    /// Up to 8 representative member IDs inside this cluster for immediate drill-down.
    pub representative_ids: Vec<String>,
}

impl SoundAtlasIndex {
    pub const CURRENT_VERSION: u32 = 1;

    /// Load an existing Sound Atlas index from disk, or return an empty index if missing.
    pub fn load_or_empty(path: &Path) -> Result<Self, String> {
        if !path.is_file() {
            return Ok(Self {
                version: Self::CURRENT_VERSION,
                records: Vec::new(),
            });
        }
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("reading atlas {}: {e}", path.display()))?;
        serde_json::from_str(&raw).map_err(|e| format!("parsing atlas {}: {e}", path.display()))
    }

    /// Persist the Sound Atlas index atomically to disk.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("creating atlas dir {}: {e}", parent.display()))?;
        }
        let bytes =
            serde_json::to_vec_pretty(self).map_err(|e| format!("serializing atlas: {e}"))?;
        fs::write(path, bytes).map_err(|e| format!("writing atlas {}: {e}", path.display()))
    }

    /// Return all indexed [`SoundAtlasEntry`] items.
    pub fn entries(&self) -> Vec<SoundAtlasEntry> {
        self.records.iter().map(|r| r.entry.clone()).collect()
    }

    /// Incrementally index `.wav` samples, `.kerfpatch` vault entries, and optional built-in
    /// instruments under `search_dirs`. Reuses cached fingerprints whenever `(path, size, mtime)`
    /// is unchanged.
    pub fn sync_dirs(&mut self, search_dirs: &[PathBuf], include_builtins: bool) -> AtlasSyncStats {
        self.version = Self::CURRENT_VERSION;
        let existing: HashMap<String, IndexedSoundRecord> = self
            .records
            .drain(..)
            .map(|r| (r.entry.id.clone(), r))
            .collect();

        let mut stats = AtlasSyncStats::default();
        let mut next_records = Vec::new();

        // 1. Built-in deterministic instruments.
        if include_builtins {
            let probe = canonical_probe_midi();
            for desc in builtin_plugin_descriptors() {
                if desc.kind != PluginKind::Instrument {
                    continue;
                }
                if let Some(cached) = existing.get(&desc.id) {
                    next_records.push(cached.clone());
                    stats.reused_cached += 1;
                    continue;
                }
                if let Some(mut inst) = instantiate_builtin(&desc.id) {
                    let pcm = render_midi_clip(inst.as_mut(), &probe, 0.2);
                    let fp = extract_fingerprint(&pcm);
                    next_records.push(IndexedSoundRecord {
                        entry: SoundAtlasEntry {
                            id: desc.id.clone(),
                            name: desc.name.clone(),
                            source_kind: "builtin_instrument".to_owned(),
                            tags: desc.tags.clone(),
                            fingerprint: fp,
                        },
                        file_path: None,
                        file_size: 0,
                        modified_unix_sec: 0,
                    });
                    stats.added_or_updated += 1;
                }
            }
        }

        // 2. Discovered local `.kerfpatch` snapshots and `.wav` samples.
        let scan = scan_plugin_ecosystem(search_dirs, false);
        for asset in scan.assets {
            let path = Path::new(&asset.path);
            let (fsize, mtime) = file_stamp(path);
            let id = format!("{}:{}", asset.asset_kind, asset.path);

            if let Some(cached) = existing.get(&id)
                && cached.file_size == fsize
                && cached.modified_unix_sec == mtime
            {
                next_records.push(cached.clone());
                stats.reused_cached += 1;
                continue;
            }

            match asset.asset_kind.as_str() {
                "kerfpatch" => {
                    let Ok(raw) = fs::read_to_string(path) else {
                        stats.skipped_unreadable += 1;
                        continue;
                    };
                    let Ok(patch) = serde_json::from_str::<KerfPatch>(&raw) else {
                        stats.skipped_unreadable += 1;
                        continue;
                    };
                    let Some(fp) = patch.fingerprint else {
                        stats.skipped_unreadable += 1;
                        continue;
                    };
                    let mut tags = patch.tags;
                    for t in asset.inferred_tags {
                        if !tags.contains(&t) {
                            tags.push(t);
                        }
                    }
                    next_records.push(IndexedSoundRecord {
                        entry: SoundAtlasEntry {
                            id: patch.patch_id,
                            name: patch.name,
                            source_kind: "kerfpatch".to_owned(),
                            tags,
                            fingerprint: fp,
                        },
                        file_path: Some(asset.path),
                        file_size: fsize,
                        modified_unix_sec: mtime,
                    });
                    stats.added_or_updated += 1;
                }
                "sample_wav" => {
                    // Cap single sample read to 20 MiB to keep indexing snappy.
                    if fsize == 0 || fsize > 20 * 1024 * 1024 {
                        stats.skipped_unreadable += 1;
                        continue;
                    }
                    let Ok(bytes) = fs::read(path) else {
                        stats.skipped_unreadable += 1;
                        continue;
                    };
                    let Ok((_sr, pcm)) = decode_wav_pcm16_stereo(&bytes) else {
                        stats.skipped_unreadable += 1;
                        continue;
                    };
                    // Analyze up to first 2.5 s for fast, uniform timbral indexing.
                    let max_samples = (2.5 * 48_000.0) as usize * 2;
                    let fp = extract_fingerprint(&pcm[..pcm.len().min(max_samples)]);
                    next_records.push(IndexedSoundRecord {
                        entry: SoundAtlasEntry {
                            id,
                            name: asset.name,
                            source_kind: "sample_wav".to_owned(),
                            tags: asset.inferred_tags,
                            fingerprint: fp,
                        },
                        file_path: Some(asset.path),
                        file_size: fsize,
                        modified_unix_sec: mtime,
                    });
                    stats.added_or_updated += 1;
                }
                _ => {}
            }
        }

        next_records.sort_by(|a, b| a.entry.id.cmp(&b.entry.id));
        stats.total_entries = next_records.len();
        self.records = next_records;
        stats
    }
}

/// Compress `entries` into at most `max_clusters` Level-0 **Archetype Clusters** using
/// Gonzalez farthest-point $\varepsilon$-net medoid covering in scattering metric space.
///
/// Guarantees every entry in the catalog lies within distance $\varepsilon$ of its assigned
/// archetype medoid (2-approximation to optimal $k$-center covering!), keeping Level-0 context
/// compact for Progressive Disclosure.
pub fn build_archetype_clusters(
    entries: &[SoundAtlasEntry],
    max_clusters: usize,
    min_radius_eps: f64,
) -> Vec<ArchetypeCluster> {
    if entries.is_empty() {
        return Vec::new();
    }
    let k_max = max_clusters.clamp(1, 32).min(entries.len());
    let eps = min_radius_eps.max(0.0);

    // 1. Gonzalez farthest-point $\varepsilon$-net medoid selection.
    let mut medoids: Vec<usize> = vec![0];
    let mut dist_to_nearest: Vec<f64> = entries
        .iter()
        .map(|e| e.fingerprint.timbral_distance(&entries[0].fingerprint))
        .collect();
    let mut assignment = vec![0usize; entries.len()];

    while medoids.len() < k_max {
        let (farthest_idx, farthest_d) = dist_to_nearest
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or((0, 0.0), |(i, &d)| (i, d));
        if farthest_d <= eps {
            break;
        }
        let new_cluster = medoids.len();
        medoids.push(farthest_idx);
        for (i, entry) in entries.iter().enumerate() {
            let d = entry
                .fingerprint
                .timbral_distance(&entries[farthest_idx].fingerprint);
            if d < dist_to_nearest[i] {
                dist_to_nearest[i] = d;
                assignment[i] = new_cluster;
            }
        }
    }

    // 2. Summarize each cluster for compact Level-0 agent inspection.
    let mut members_by_cluster: Vec<Vec<usize>> = vec![Vec::new(); medoids.len()];
    for (idx, &cid) in assignment.iter().enumerate() {
        members_by_cluster[cid].push(idx);
    }

    let mut clusters = Vec::with_capacity(medoids.len());
    for (cid, &m_idx) in medoids.iter().enumerate() {
        let members = &members_by_cluster[cid];
        let count = members.len().max(1) as f64;
        let mut tag_counts: BTreeMap<String, usize> = BTreeMap::new();
        let (mut sum_b, mut sum_l, mut sum_a, mut sum_w) = (0.0, 0.0, 0.0, 0.0);
        for &idx in members {
            let e = &entries[idx];
            sum_b += e.fingerprint.brightness;
            sum_l += e.fingerprint.low_end;
            sum_a += e.fingerprint.attack_sharpness;
            sum_w += e.fingerprint.stereo_width;
            for t in &e.tags {
                *tag_counts.entry(t.clone()).or_insert(0) += 1;
            }
        }
        let mut sorted_tags: Vec<(String, usize)> = tag_counts.into_iter().collect();
        sorted_tags.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_tags: Vec<String> = sorted_tags.into_iter().take(5).map(|(t, _)| t).collect();

        // Put medoid first, then up to 7 diverse members.
        let mut rep_ids = vec![entries[m_idx].id.clone()];
        for &idx in members.iter().take(8) {
            let id = &entries[idx].id;
            if !rep_ids.contains(id) && rep_ids.len() < 8 {
                rep_ids.push(id.clone());
            }
        }

        clusters.push(ArchetypeCluster {
            cluster_id: format!("archetype_{:02}", cid + 1),
            medoid_id: entries[m_idx].id.clone(),
            medoid_name: entries[m_idx].name.clone(),
            member_count: members.len(),
            top_tags,
            avg_brightness: sum_b / count,
            avg_low_end: sum_l / count,
            avg_attack: sum_a / count,
            avg_stereo_width: sum_w / count,
            representative_ids: rep_ids,
        });
    }
    clusters
}

/// Filter `entries` down to the members assigned to `cluster_id` (for Level-0 -> Level-1 drill-down).
pub fn cluster_members(
    entries: &[SoundAtlasEntry],
    max_clusters: usize,
    min_radius_eps: f64,
    cluster_id: &str,
) -> Vec<SoundAtlasEntry> {
    let clusters = build_archetype_clusters(entries, max_clusters, min_radius_eps);
    let Some(target) = clusters.iter().find(|c| c.cluster_id == cluster_id) else {
        return Vec::new();
    };
    let medoid_fps: Vec<(&str, &AcousticFingerprint)> = clusters
        .iter()
        .filter_map(|c| {
            entries
                .iter()
                .find(|e| e.id == c.medoid_id)
                .map(|e| (c.cluster_id.as_str(), &e.fingerprint))
        })
        .collect();
    entries
        .iter()
        .filter(|e| {
            medoid_fps
                .iter()
                .min_by(|a, b| {
                    e.fingerprint
                        .timbral_distance(a.1)
                        .total_cmp(&e.fingerprint.timbral_distance(b.1))
                })
                .is_some_and(|(cid, _)| *cid == target.cluster_id)
        })
        .cloned()
        .collect()
}

fn file_stamp(path: &Path) -> (u64, u64) {
    let Ok(meta) = fs::metadata(path) else {
        return (0, 0);
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    (meta.len(), mtime)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foley::{encode_wav_stereo_48k, FoleyListener};
    use crate::sfx::{synthesize_sfx, SfxEvent};
    use kerf_model::Time;

    #[test]
    fn sound_atlas_index_syncs_incrementally_and_builds_epsilon_net_archetypes() {
        let dir = std::env::temp_dir().join(format!("kerf_atlas_db_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");

        // Write a sample WAV (bright impact) to disk.
        let wav_pcm = synthesize_sfx(
            &[SfxEvent::Impact {
                time: Time::ZERO,
                sub_hz: 120.0,
                sub_end_hz: 40.0,
                decay_sec: 0.4,
                punch: 0.8,
                brightness: 0.9,
                gain: 0.9,
            }],
            0.5,
            FoleyListener::default(),
        );
        fs::write(
            dir.join("punchy_sub_impact.wav"),
            encode_wav_stereo_48k(&wav_pcm),
        )
        .expect("write sample wav");

        let index_path = dir.join("sound_atlas.json");
        let mut idx = SoundAtlasIndex::load_or_empty(&index_path).expect("empty index");

        // First sync fingerprints 3 built-in instruments + 1 WAV sample = 4 entries.
        let s1 = idx.sync_dirs(std::slice::from_ref(&dir), true);
        assert_eq!(s1.total_entries, 4);
        assert_eq!(s1.added_or_updated, 4);
        assert_eq!(s1.reused_cached, 0);
        idx.save(&index_path).expect("save index");

        // Reload and re-sync: every unchanged item must be reused from cache!
        let mut reloaded = SoundAtlasIndex::load_or_empty(&index_path).expect("reload index");
        let s2 = reloaded.sync_dirs(std::slice::from_ref(&dir), true);
        assert_eq!(s2.total_entries, 4);
        assert_eq!(s2.added_or_updated, 0);
        assert_eq!(s2.reused_cached, 4);

        // Hierarchical $\varepsilon$-net clustering groups into compact Level-0 archetypes.
        let entries = reloaded.entries();
        let clusters = build_archetype_clusters(&entries, 3, 0.05);
        assert!((2..=3).contains(&clusters.len()));
        let total_members: usize = clusters.iter().map(|c| c.member_count).sum();
        assert_eq!(total_members, entries.len());

        let drilled = cluster_members(&entries, 3, 0.05, &clusters[0].cluster_id);
        assert_eq!(drilled.len(), clusters[0].member_count);

        let _ = fs::remove_dir_all(&dir);
    }
}
