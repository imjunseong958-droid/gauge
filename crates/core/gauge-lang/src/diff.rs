//! Line diffs between two printed documents.
//!
//! Printing is deterministic and omits defaults, so the unified diff of two
//! documents reads as the edit itself: a trimmed clip is one changed line.

use std::collections::HashMap;
use std::fmt::Write as _;

/// Lines of context around each change.
const CONTEXT: usize = 2;
/// Maximum 2D LCS cells allocated for a gap with no unique anchors (~512 KiB worst case).
const SMALL_LCS_CELLS: usize = 65_536;
/// Maximum recursion depth for patience anchor splitting on nested duplicate lines.
const MAX_PATIENCE_DEPTH: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Edit {
    Keep,
    Remove,
    Add,
}

/// A unified diff of `before` against `after`, or an empty string when they
/// are equal.
pub fn diff_text(before: &str, after: &str) -> String {
    let old: Vec<&str> = before.lines().collect();
    let new: Vec<&str> = after.lines().collect();
    let edits = edits(&old, &new);
    if edits.iter().all(|edit| *edit == Edit::Keep) {
        return String::new();
    }
    let mut out = String::from("--- before\n+++ after\n");
    // Positions in `old` and `new` reached before each edit.
    let mut positions = Vec::with_capacity(edits.len() + 1);
    let (mut i, mut j) = (0, 0);
    for edit in &edits {
        positions.push((i, j));
        match edit {
            Edit::Keep => {
                i += 1;
                j += 1;
            }
            Edit::Remove => i += 1,
            Edit::Add => j += 1,
        }
    }
    positions.push((i, j));
    let mut start = 0;
    while let Some(first) = (start..edits.len()).find(|&k| edits[k] != Edit::Keep) {
        let from = first.saturating_sub(CONTEXT);
        let mut end = first;
        // Extend the hunk while the next change is within two contexts.
        loop {
            while end < edits.len() && edits[end] != Edit::Keep {
                end += 1;
            }
            let next = (end..edits.len()).find(|&k| edits[k] != Edit::Keep);
            match next {
                Some(next) if next - end <= CONTEXT * 2 => end = next,
                _ => break,
            }
        }
        let to = (end + CONTEXT).min(edits.len());
        let (old_start, new_start) = positions[from];
        let (old_end, new_end) = positions[to];
        writeln!(
            out,
            "@@ -{} +{} @@",
            range(old_start, old_end - old_start),
            range(new_start, new_end - new_start)
        )
        .expect("writing to a String cannot fail");
        for (k, edit) in edits.iter().enumerate().take(to).skip(from) {
            let (i, j) = positions[k];
            match edit {
                Edit::Keep => writeln!(out, " {}", old[i]),
                Edit::Remove => writeln!(out, "-{}", old[i]),
                Edit::Add => writeln!(out, "+{}", new[j]),
            }
            .expect("writing to a String cannot fail");
        }
        start = to;
    }
    out
}

fn range(start: usize, len: usize) -> String {
    match len {
        0 => format!("{start},0"),
        1 => format!("{}", start + 1),
        _ => format!("{},{len}", start + 1),
    }
}

fn edits(old: &[&str], new: &[&str]) -> Vec<Edit> {
    let mut out = Vec::with_capacity(old.len().max(new.len()));
    edits_into(old, new, 0, &mut out);
    out
}

fn edits_into(old: &[&str], new: &[&str], depth: usize, out: &mut Vec<Edit>) {
    let prefix = old.iter().zip(new).take_while(|(a, b)| a == b).count();
    let suffix = old[prefix..]
        .iter()
        .rev()
        .zip(new[prefix..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let a = &old[prefix..old.len() - suffix];
    let b = &new[prefix..new.len() - suffix];
    out.extend(std::iter::repeat_n(Edit::Keep, prefix));

    if a.is_empty() {
        out.extend(std::iter::repeat_n(Edit::Add, b.len()));
    } else if b.is_empty() {
        out.extend(std::iter::repeat_n(Edit::Remove, a.len()));
    } else if a.len() == 1 && b.len() == 1 {
        // Prefix/suffix stripping already guarantees `a[0] != b[0]`.
        out.push(Edit::Remove);
        out.push(Edit::Add);
    } else if depth < MAX_PATIENCE_DEPTH {
        // Count line frequencies in O(|a| + |b|) to both detect disjoint blocks
        // (zero common lines) and find unique common anchors (Patience Diff).
        let mut counts: HashMap<&str, (u32, u32, usize)> = HashMap::with_capacity(a.len());
        for &line in a {
            let entry = counts.entry(line).or_insert((0, 0, 0));
            entry.0 = entry.0.saturating_add(1);
        }
        let mut any_common = false;
        for (j, &line) in b.iter().enumerate() {
            if let Some(entry) = counts.get_mut(line) {
                any_common = true;
                entry.1 = entry.1.saturating_add(1);
                entry.2 = j;
            }
        }
        if !any_common {
            out.extend(std::iter::repeat_n(Edit::Remove, a.len()));
            out.extend(std::iter::repeat_n(Edit::Add, b.len()));
        } else {
            let mut unique: Vec<(usize, usize)> = Vec::new();
            for (i, &line) in a.iter().enumerate() {
                if let Some(&(1, 1, j)) = counts.get(line) {
                    unique.push((i, j));
                }
            }
            drop(counts);
            if !unique.is_empty() {
                let anchors = longest_increasing_anchors(&unique);
                drop(unique);
                let (mut ai, mut bi) = (0, 0);
                for (i, j) in anchors {
                    edits_into(&a[ai..i], &b[bi..j], depth + 1, out);
                    out.push(Edit::Keep);
                    ai = i + 1;
                    bi = j + 1;
                }
                edits_into(&a[ai..], &b[bi..], depth + 1, out);
            } else {
                drop(unique);
                lcs_or_block(a, b, out);
            }
        }
    } else {
        lcs_or_block(a, b, out);
    }

    out.extend(std::iter::repeat_n(Edit::Keep, suffix));
}

fn longest_increasing_anchors(unique: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut tails: Vec<usize> = Vec::new();
    let mut prev: Vec<Option<usize>> = vec![None; unique.len()];
    for (idx, &(_, j)) in unique.iter().enumerate() {
        let pos = tails.partition_point(|&tail_idx| unique[tail_idx].1 < j);
        if pos > 0 {
            prev[idx] = Some(tails[pos - 1]);
        }
        if pos == tails.len() {
            tails.push(idx);
        } else {
            tails[pos] = idx;
        }
    }
    let mut anchors = Vec::with_capacity(tails.len());
    let mut cur = tails.last().copied();
    while let Some(idx) = cur {
        anchors.push(unique[idx]);
        cur = prev[idx];
    }
    anchors.reverse();
    anchors
}

fn lcs_or_block(a: &[&str], b: &[&str], out: &mut Vec<Edit>) {
    if a.len().saturating_mul(b.len()) > SMALL_LCS_CELLS {
        out.extend(std::iter::repeat_n(Edit::Remove, a.len()));
        out.extend(std::iter::repeat_n(Edit::Add, b.len()));
        return;
    }
    // Longest common subsequence, filled from the end.
    let width = b.len() + 1;
    let mut lcs = vec![0u32; (a.len() + 1) * width];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            lcs[i * width + j] = if a[i] == b[j] {
                lcs[(i + 1) * width + j + 1] + 1
            } else {
                lcs[(i + 1) * width + j].max(lcs[i * width + j + 1])
            };
        }
    }
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if i < a.len() && j < b.len() && a[i] == b[j] {
            out.push(Edit::Keep);
            i += 1;
            j += 1;
        } else if i < a.len()
            && (j == b.len() || lcs[(i + 1) * width + j] >= lcs[i * width + j + 1])
        {
            out.push(Edit::Remove);
            i += 1;
        } else {
            out.push(Edit::Add);
            j += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reconstruct<'a>(old: &[&'a str], new: &[&'a str], script: &[Edit]) -> Vec<&'a str> {
        let (mut i, mut j) = (0, 0);
        let mut built = Vec::new();
        for edit in script {
            match edit {
                Edit::Keep => {
                    assert_eq!(old[i], new[j], "Keep must match equal lines");
                    built.push(old[i]);
                    i += 1;
                    j += 1;
                }
                Edit::Remove => {
                    i += 1;
                }
                Edit::Add => {
                    built.push(new[j]);
                    j += 1;
                }
            }
        }
        assert_eq!((i, j), (old.len(), new.len()));
        built
    }

    #[test]
    fn patience_diff_reconstructs_target_and_anchors_large_documents() {
        // 1. Scattered edits across a 4,000-line unique-ID document must anchor on
        //    unchanged lines and emit 3 small hunks instead of a 4,000-line block replacement.
        let before_lines: Vec<String> = (0..4_000)
            .map(|i| format!("    clip c{i} media=m1 at={i}f dur=24f opacity=1"))
            .collect();
        let mut after_lines = before_lines.clone();
        after_lines[10] = "    clip c10 media=m1 at=10f dur=24f opacity=0.5".into();
        after_lines[2_000] = "    clip c2000 media=m1 at=2000f dur=24f opacity=0.5".into();
        after_lines[3_990] = "    clip c3990 media=m1 at=3990f dur=24f opacity=0.5".into();
        let old_refs: Vec<&str> = before_lines.iter().map(String::as_str).collect();
        let new_refs: Vec<&str> = after_lines.iter().map(String::as_str).collect();
        let script = edits(&old_refs, &new_refs);
        assert_eq!(reconstruct(&old_refs, &new_refs, &script), new_refs);
        assert_eq!(
            script.iter().filter(|e| **e == Edit::Keep).count(),
            3_997,
            "unique anchors must keep all 3,997 unchanged lines"
        );
        let diff = diff_text(&before_lines.join("\n"), &after_lines.join("\n"));
        assert_eq!(diff.matches("@@ ").count(), 3);

        // 2. Bulk disjoint edit (all 4,000 lines changed) takes the O(N) disjoint fast path.
        let bulk_after: Vec<String> = (0..4_000)
            .map(|i| format!("    clip c{i} media=m1 at={i}f dur=24f opacity=0.8"))
            .collect();
        let bulk_refs: Vec<&str> = bulk_after.iter().map(String::as_str).collect();
        let bulk_script = edits(&old_refs, &bulk_refs);
        assert_eq!(reconstruct(&old_refs, &bulk_refs, &bulk_script), bulk_refs);
        assert_eq!(bulk_script.iter().filter(|e| **e == Edit::Keep).count(), 0);

        // 3. Pseudorandom sequences with heavy duplication, insertions, deletions, and swaps
        //    must always reconstruct `new` verbatim.
        let vocab = ["a", "b", "c", "d", "u1", "u2", "u3", "end", ""];
        let mut seed = 0x5eed_cafe_1234_5678u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 32
        };
        for _ in 0..80 {
            let n = (next() % 40) as usize;
            let m = (next() % 40) as usize;
            let a: Vec<&str> = (0..n)
                .map(|_| vocab[(next() as usize) % vocab.len()])
                .collect();
            let b: Vec<&str> = (0..m)
                .map(|_| vocab[(next() as usize) % vocab.len()])
                .collect();
            let s = edits(&a, &b);
            assert_eq!(reconstruct(&a, &b, &s), b);
            let txt = diff_text(&a.join("\n"), &b.join("\n"));
            assert_eq!(
                txt.is_empty(),
                a.join("\n").lines().eq(b.join("\n").lines())
            );
        }

        // 4. Empty, single-line, hunk header formatting, and context-merge boundary (2*CONTEXT).
        assert_eq!(diff_text("", ""), "");
        let added_only = diff_text("", "only");
        assert!(
            added_only.contains("@@ -0,0 +1 @@\n+only\n"),
            "{added_only}"
        );
        let removed_only = diff_text("only", "");
        assert!(
            removed_only.contains("@@ -1 +0,0 @@\n-only\n"),
            "{removed_only}"
        );
        // 4 unchanged lines (== 2*CONTEXT) merge into 1 hunk; 5 unchanged lines split into 2 hunks.
        let merged = diff_text("a1\nk1\nk2\nk3\nk4\nb1", "a2\nk1\nk2\nk3\nk4\nb2");
        assert_eq!(merged.matches("@@ ").count(), 1, "{merged}");
        let split = diff_text("a1\nk1\nk2\nk3\nk4\nk5\nb1", "a2\nk1\nk2\nk3\nk4\nk5\nb2");
        assert_eq!(split.matches("@@ ").count(), 2, "{split}");

        // 5. Large gap with zero unique lines (exceeds SMALL_LCS_CELLS) and deep nested
        //    duplicates (exceeds MAX_PATIENCE_DEPTH) stay bounded and reconstruct verbatim.
        let non_unique_a: Vec<&str> = (0..600)
            .map(|i| if i % 2 == 0 { "x" } else { "y" })
            .collect();
        let non_unique_b: Vec<&str> = (0..600)
            .map(|i| if i % 2 == 0 { "y" } else { "z" })
            .collect();
        let nu_script = edits(&non_unique_a, &non_unique_b);
        assert_eq!(
            reconstruct(&non_unique_a, &non_unique_b, &nu_script),
            non_unique_b
        );

        // Nested layers where each `L{d}` has multiplicity `d + 1` (plus mismatched sentinels so
        // prefix/suffix stripping is 0), forcing recursion all the way past MAX_PATIENCE_DEPTH (32).
        let mut deep_a: Vec<String> = Vec::new();
        let mut deep_b: Vec<String> = Vec::new();
        for d in 0..36 {
            deep_a.push(format!("A{d}"));
            deep_b.push(format!("B{d}"));
            for inner in (d + 1)..36 {
                deep_a.push(format!("L{inner}"));
                deep_b.push(format!("L{inner}"));
            }
            deep_a.push(format!("L{d}"));
            deep_b.push(format!("L{d}"));
        }
        deep_a.push("END_A".into());
        deep_b.push("END_B".into());
        let da_refs: Vec<&str> = deep_a.iter().map(String::as_str).collect();
        let db_refs: Vec<&str> = deep_b.iter().map(String::as_str).collect();
        let deep_script = edits(&da_refs, &db_refs);
        assert_eq!(reconstruct(&da_refs, &db_refs, &deep_script), db_refs);
    }
}
