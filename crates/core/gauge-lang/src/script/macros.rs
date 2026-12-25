//! Pure, terminating macro lowering for Gauge edit scripts (Two-Tier Authoring).
//!
//! Expands compact layout constructs (`let`, bounded `for ... end`, `grid`, `pills ... end`)
//! into flat, canonical Gauge edit operations before execution, keeping `project.gauge` purely
//! declarative, Git-mergeable, SHA-256 cacheable, and bidirectionally editable in the GUI.
//! High-level procedural scenes and lighting rigs live in the standard Python SDK (`sdk/python/gpy`).
//!
//! When supplied with the current [`Project`] via [`expand_script_for`], layout macros perform
//! **idempotent Lens reconciliation**: clips that already exist under deterministic provenance IDs
//! are updated in-place via `set`/`move`/`trim` (preserving human-added effects, masks, and
//! keyframes without triggering `id.taken` or `id.retired`), while tombstoned prefixes advance
//! automatically to a fresh unretired generation.

use crate::text::Clock;
use gauge_model::{Diagnostic, Project, Time};
use std::collections::{HashMap, HashSet};

/// Hard upper bound on loop iterations so macro expansion is strictly total (terminating).
const MAX_ITERS: usize = 256;
/// Hard upper bound on expanded lines to prevent accidental runaway scripts.
const MAX_EXPANDED_LINES: usize = 4096;

#[derive(Clone, Debug)]
enum MacroVal {
    Text(String),
    Tuple(Vec<String>),
}

/// Read-only project snapshot + active sequence cursor used for idempotent Lens reconciliation.
struct MacroCtx<'a> {
    project: Option<&'a Project>,
    active_seq: Option<String>,
    created_tracks: HashSet<(String, String)>,
    created_clips: HashSet<String>,
    /// Indexed clip lookup: `(sequence_id, clip_id) -> (track_id, &Clip)`.
    clips_by_seq: HashMap<(&'a str, &'a str), (&'a str, &'a gauge_model::Clip)>,
    /// Set of all live clip ids across the project.
    all_clips: HashSet<&'a str>,
}

struct ClipUpsert<'a> {
    mode: &'a str,
    content: &'a str,
    at: &'a str,
    dur: &'a str,
    track: &'a str,
    id: &'a str,
    props: &'a str,
}

impl<'a> MacroCtx<'a> {
    fn new(project: Option<&'a Project>) -> Self {
        let active_seq = project
            .and_then(|p| p.sequences.first())
            .map(|s| s.id.to_string());
        let mut clips_by_seq = HashMap::new();
        let mut all_clips = HashSet::new();
        if let Some(p) = project {
            for seq in &p.sequences {
                for track in &seq.tracks {
                    for clip in &track.clips {
                        all_clips.insert(clip.id.as_str());
                        clips_by_seq
                            .entry((seq.id.as_str(), clip.id.as_str()))
                            .or_insert((track.id.as_str(), clip));
                    }
                }
            }
        }
        Self {
            project,
            active_seq,
            created_tracks: HashSet::new(),
            created_clips: HashSet::new(),
            clips_by_seq,
            all_clips,
        }
    }

    fn current_seq(&self) -> Option<&'a gauge_model::Sequence> {
        let p = self.project?;
        match self.active_seq.as_deref() {
            Some(id) => p.sequence(id),
            None => p.sequences.first(),
        }
    }

    fn track_exists(&self, track_id: &str) -> bool {
        let seq_id = self.active_seq.as_deref().unwrap_or("");
        if self
            .created_tracks
            .contains(&(seq_id.to_owned(), track_id.to_owned()))
        {
            return true;
        }
        self.current_seq()
            .is_some_and(|s| s.track(track_id).is_some())
    }

    fn ensure_video_track(&mut self, track_id: &str, name: &str, out: &mut Vec<String>) {
        if !self.track_exists(track_id) {
            out.push(format!("track add {track_id} video name=\"{name}\""));
            let seq_id = self.active_seq.clone().unwrap_or_default();
            self.created_tracks.insert((seq_id, track_id.to_owned()));
        }
    }

    fn clip_live_on_active(&self, id: &str) -> Option<(&'a str, &'a gauge_model::Clip)> {
        let seq = self.current_seq()?;
        self.clips_by_seq.get(&(seq.id.as_str(), id)).copied()
    }

    fn clip_exists_anywhere(&self, id: &str) -> bool {
        self.created_clips.contains(id) || self.all_clips.contains(id)
    }

    fn is_retired(&self, id: &str) -> bool {
        self.project.is_some_and(|p| p.retired.contains(id))
    }

    /// Resolve a macro prefix against tombstoned IDs: if `<base>_0<suffix>` is live, keep `base`
    /// so we reconcile in place; if it was deleted/retired, advance to `<base>_g2`, `<base>_g3`, ...
    fn resolve_prefix(&self, base: &str, probe_suffix: &str) -> String {
        let probe0 = format!("{base}_0{probe_suffix}");
        if !self.is_retired(&probe0) {
            return base.to_owned();
        }
        for gen_idx in 2..=64 {
            let cand = format!("{base}_g{gen_idx}");
            let probe = format!("{cand}_0{probe_suffix}");
            if !self.is_retired(&probe) {
                return cand;
            }
        }
        base.to_owned()
    }

    fn parse_seq_time(&self, raw: &str) -> Option<Time> {
        let seq = self.current_seq()?;
        let clock = Clock::of_sequence(seq);
        clock
            .position(raw)
            .ok()
            .or_else(|| clock.duration(raw).ok())
    }

    fn parse_seq_dur(&self, raw: &str) -> Option<Time> {
        let seq = self.current_seq()?;
        Clock::of_sequence(seq).duration(raw).ok()
    }

    /// Emit either a fresh `overwrite` (when `spec.id` does not exist) or minimal in-place
    /// Lens reconciliation ops (`move`/`trim`/`set`) when `spec.id` is already live on the active
    /// sequence, preserving human-added effects, masks, keyframes, and Git ID stability.
    fn emit_clip_upsert(&mut self, spec: ClipUpsert<'_>, out: &mut Vec<String>) {
        let ClipUpsert {
            mode,
            content: content_spec,
            at,
            dur,
            track,
            id: clip_id,
            props,
        } = spec;
        if let Some((cur_track, existing)) = self.clip_live_on_active(clip_id) {
            let target_at = self.parse_seq_time(at);
            let target_dur = self.parse_seq_dur(dur);
            if let Some(t_at) = target_at
                && (cur_track != track || existing.start != t_at)
            {
                out.push(format!("move {clip_id} on={track} at={at}"));
            }
            if let (Some(t_at), Some(t_dur)) = (target_at, target_dur)
                && existing.duration != t_dur
                && let Some(seq) = self.current_seq()
            {
                let end_frames = seq.rate.frames_round(t_at + t_dur);
                out.push(format!("trim {clip_id} out to={end_frames}f"));
            }
            if !props.trim().is_empty() {
                out.push(format!("set {clip_id} {props}"));
            }
        } else {
            let id_resolved = if self.clip_exists_anywhere(clip_id) || self.is_retired(clip_id) {
                (2..=64)
                    .map(|g| format!("{clip_id}_g{g}"))
                    .find(|c| !self.clip_exists_anywhere(c) && !self.is_retired(c))
                    .unwrap_or_else(|| clip_id.to_owned())
            } else {
                clip_id.to_owned()
            };
            self.created_clips.insert(id_resolved.clone());
            if props.trim().is_empty() {
                out.push(format!(
                    "{mode} {content_spec} at={at} dur={dur} on={track} as={id_resolved}"
                ));
            } else {
                out.push(format!(
                    "{mode} {content_spec} at={at} dur={dur} on={track} as={id_resolved} {props}"
                ));
            }
        }
    }
}

/// Returns true if `line` contains `${` outside double-quoted string literals and `#` comments.
fn has_unquoted_interp(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_quotes = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_quotes => {
                i += 2;
                continue;
            }
            b'"' => in_quotes = !in_quotes,
            b'#' if !in_quotes => break,
            b'$' if !in_quotes && bytes.get(i + 1) == Some(&b'{') => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

/// Project-aware pure script macro expansion with idempotent Lens reconciliation on live clips.
pub fn expand_script_for(
    project: Option<&Project>,
    script: &str,
) -> Result<String, Vec<Diagnostic>> {
    // Fast-path: scripts without macro syntax pass through verbatim with exact line numbers.
    // Ignore `${` inside quoted string literals or `#` comments so literal text like `text="Cost ${10}"`
    // is never mangled or rejected as a macro expression.
    let has_macro = script.lines().any(|l| {
        let t = l.trim();
        t.starts_with("let ")
            || t.starts_with("for ")
            || t.starts_with("grid ")
            || t == "pills"
            || t.starts_with("pills ")
            || t == "end"
            || has_unquoted_interp(t)
    });
    if !has_macro {
        return Ok(script.to_owned());
    }
    let raw_lines: Vec<(usize, &str)> = script
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l))
        .collect();
    let mut env: HashMap<String, String> = HashMap::new();
    let mut out: Vec<String> = Vec::new();
    let mut ctx = MacroCtx::new(project);
    expand_block(&raw_lines, &mut env, &mut ctx, &mut out, 0)?;
    Ok(out.join("\n"))
}

fn macro_err(line_no: usize, message: impl Into<String>) -> Vec<Diagnostic> {
    vec![Diagnostic::error("script.macro", message.into()).at(line_no, 1)]
}

fn expand_block(
    lines: &[(usize, &str)],
    env: &mut HashMap<String, String>,
    ctx: &mut MacroCtx<'_>,
    out: &mut Vec<String>,
    depth: usize,
) -> Result<(), Vec<Diagnostic>> {
    if depth > 8 {
        let ln = lines.first().map_or(1, |(n, _)| *n);
        return Err(macro_err(ln, "macro nesting exceeds maximum depth of 8"));
    }
    let mut idx = 0;
    while idx < lines.len() {
        let (line_no, raw) = lines[idx];
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            idx += 1;
            continue;
        }
        // `let <name> = <expr>`
        if let Some(rest) = trimmed.strip_prefix("let ") {
            let (name, expr) = rest
                .split_once('=')
                .ok_or_else(|| macro_err(line_no, "`let` requires `<name> = <value>`"))?;
            let name = name.trim();
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return Err(macro_err(
                    line_no,
                    format!("invalid variable name `{name}` in `let`"),
                ));
            }
            let interp = interpolate(expr.trim(), env, line_no)?;
            let val = eval_scalar_or_text(&interp);
            env.insert(name.to_owned(), val);
            idx += 1;
            continue;
        }

        // `for <var> in <spec>` ... `end`
        if let Some(rest) = trimmed.strip_prefix("for ") {
            let body_start = idx + 1;
            let body_end = find_matching_end(lines, body_start, line_no)?;
            let (vars, items) = parse_for_header(rest, env, line_no)?;
            if items.len() > MAX_ITERS {
                return Err(macro_err(
                    line_no,
                    format!(
                        "`for` loop has {} iterations (maximum is {MAX_ITERS})",
                        items.len()
                    ),
                ));
            }
            let body = &lines[body_start..body_end];
            let saved = env.clone();
            for (iter_idx, item) in items.iter().enumerate() {
                env.insert("index".to_owned(), iter_idx.to_string());
                match (&vars[..], item) {
                    ([single], MacroVal::Text(v)) => {
                        env.insert(single.clone(), v.clone());
                    }
                    (many, MacroVal::Tuple(vals)) if many.len() == vals.len() => {
                        for (k, v) in many.iter().zip(vals) {
                            env.insert(k.clone(), v.clone());
                        }
                    }
                    (many, MacroVal::Text(v)) if many.len() == 2 => {
                        // Convenience: `for (i, item) in [...]` binds index + value.
                        env.insert(many[0].clone(), iter_idx.to_string());
                        env.insert(many[1].clone(), v.clone());
                    }
                    _ => {
                        return Err(macro_err(
                            line_no,
                            format!(
                                "`for` destructuring mismatch: {} variables vs item `{item:?}`",
                                vars.len()
                            ),
                        ));
                    }
                }
                expand_block(body, env, ctx, out, depth + 1)?;
                if out.len() > MAX_EXPANDED_LINES {
                    return Err(macro_err(
                        line_no,
                        format!("macro expansion exceeded {MAX_EXPANDED_LINES} lines"),
                    ));
                }
            }
            *env = saved;
            idx = body_end + 1;
            continue;
        }

        // `pills on=<bg_track>,<txt_track> [prefix=sub] [y=0.38] ...` ... `end`
        if trimmed == "pills" || trimmed.starts_with("pills ") {
            let body_start = idx + 1;
            let body_end = find_matching_end(lines, body_start, line_no)?;
            let header = interpolate(trimmed, env, line_no)?;
            expand_pills(
                &header,
                &lines[body_start..body_end],
                env,
                ctx,
                out,
                line_no,
            )?;
            idx = body_end + 1;
            continue;
        }

        // `grid rows=<R> cols=<C> at=<pos> dur=<dur> on=<tracks> ...`
        if trimmed.starts_with("grid ") {
            let expanded_line = interpolate(trimmed, env, line_no)?;
            expand_grid(&expanded_line, ctx, out, line_no)?;
            idx += 1;
            continue;
        }

        if trimmed == "end" {
            return Err(macro_err(
                line_no,
                "unexpected `end` without matching `for` or `pills`",
            ));
        }

        let expanded = interpolate(raw, env, line_no)?;
        let exp_trim = expanded.trim();
        if let Some(tok) = exp_trim
            .strip_prefix("use ")
            .and_then(|s| s.split_whitespace().next())
        {
            ctx.active_seq = Some(tok.to_owned());
        } else if let Some(tok) = exp_trim
            .strip_prefix("track add ")
            .and_then(|s| s.split_whitespace().next())
        {
            let seq_id = ctx.active_seq.clone().unwrap_or_default();
            ctx.created_tracks.insert((seq_id, tok.to_owned()));
        }
        out.push(expanded);
        if out.len() > MAX_EXPANDED_LINES {
            return Err(macro_err(
                line_no,
                format!("macro expansion exceeded {MAX_EXPANDED_LINES} lines"),
            ));
        }
        idx += 1;
    }
    Ok(())
}

fn find_matching_end(
    lines: &[(usize, &str)],
    start: usize,
    open_line: usize,
) -> Result<usize, Vec<Diagnostic>> {
    let mut nesting = 1usize;
    for (offset, (_, raw)) in lines[start..].iter().enumerate() {
        let t = raw.trim();
        if t.starts_with("for ") || t == "pills" || t.starts_with("pills ") {
            nesting += 1;
        } else if t == "end" {
            nesting -= 1;
            if nesting == 0 {
                return Ok(start + offset);
            }
        }
    }
    Err(macro_err(
        open_line,
        "unclosed `for`/`pills` block: missing `end`",
    ))
}

fn parse_for_header(
    rest: &str,
    env: &HashMap<String, String>,
    line_no: usize,
) -> Result<(Vec<String>, Vec<MacroVal>), Vec<Diagnostic>> {
    let (lhs, rhs) = rest.split_once(" in ").ok_or_else(|| {
        macro_err(
            line_no,
            "`for` syntax: `for <var> in <start>..<end>` or `for <var> in [...]`",
        )
    })?;
    let lhs = lhs.trim();
    let vars: Vec<String> =
        if let Some(inner) = lhs.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
            inner
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect()
        } else {
            vec![lhs.to_owned()]
        };
    if vars.is_empty() {
        return Err(macro_err(
            line_no,
            "`for` requires at least one loop variable",
        ));
    }
    let rhs_interp = interpolate(rhs.trim(), env, line_no)?;
    let rhs = rhs_interp.trim();
    if let Some(inner) = rhs.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let items = parse_list_items(inner, line_no)?;
        return Ok((vars, items));
    }
    if let Some((a, b)) = rhs.split_once("..") {
        let inclusive = b.starts_with('=');
        let b_str = b.strip_prefix('=').unwrap_or(b).trim();
        let start: i64 = eval_int_expr(a.trim(), env, line_no)?;
        let end: i64 = eval_int_expr(b_str, env, line_no)?;
        let count: i128 = if inclusive {
            i128::from(end) - i128::from(start) + 1
        } else {
            i128::from(end) - i128::from(start)
        };
        if count > MAX_ITERS as i128 {
            return Err(macro_err(
                line_no,
                format!("`for` loop has {count} iterations (maximum is {MAX_ITERS})"),
            ));
        }
        let items = if count <= 0 {
            Vec::new()
        } else {
            (0..count as usize)
                .map(|k| MacroVal::Text((start + k as i64).to_string()))
                .collect()
        };
        return Ok((vars, items));
    }
    Err(macro_err(
        line_no,
        format!("invalid `for` range/list `{rhs}`: expected `0..4` or `[a, b, c]`"),
    ))
}

fn parse_list_items(inner: &str, line_no: usize) -> Result<Vec<MacroVal>, Vec<Diagnostic>> {
    let mut items = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut paren_depth = 0usize;
    let mut chars = inner.chars().peekable();
    let flush = |buf: &mut String, out: &mut Vec<MacroVal>| -> Result<(), Vec<Diagnostic>> {
        let s = buf.trim();
        if s.is_empty() {
            buf.clear();
            return Ok(());
        }
        if let Some(tup) = s.strip_prefix('(').and_then(|t| t.strip_suffix(')')) {
            let parts = split_csv_quoted(tup);
            out.push(MacroVal::Tuple(parts));
        } else {
            out.push(MacroVal::Text(unquote(s)));
        }
        buf.clear();
        Ok(())
    };
    while let Some(c) = chars.next() {
        match c {
            '\\' if in_quotes => {
                cur.push(c);
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            }
            '"' => {
                in_quotes = !in_quotes;
                cur.push(c);
            }
            '(' if !in_quotes => {
                paren_depth += 1;
                cur.push(c);
            }
            ')' if !in_quotes => {
                if paren_depth == 0 {
                    return Err(macro_err(line_no, "unmatched `)` in `for` list"));
                }
                paren_depth -= 1;
                cur.push(c);
            }
            ',' if !in_quotes && paren_depth == 0 => {
                flush(&mut cur, &mut items)?;
            }
            _ => cur.push(c),
        }
    }
    flush(&mut cur, &mut items)?;
    Ok(items)
}

fn split_csv_quoted(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if in_quotes => {
                if let Some(n) = chars.next() {
                    cur.push(n);
                }
            }
            '"' => {
                in_quotes = !in_quotes;
                cur.push(c);
            }
            ',' if !in_quotes => {
                out.push(unquote(cur.trim()));
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(unquote(cur.trim()));
    }
    out
}

fn unquote(s: &str) -> String {
    if let Some(inner) = s.strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
        inner.replace("\\\"", "\"").replace("\\\\", "\\")
    } else {
        s.to_owned()
    }
}

/// Interpolate `${expr}` templates using variables in `env`, supporting numeric and unit-suffixed
/// arithmetic (`${i*24f}`, `${-0.25 + col*0.5}`, `${i*0.5s}`).
fn interpolate(
    text: &str,
    env: &HashMap<String, String>,
    line_no: usize,
) -> Result<String, Vec<Diagnostic>> {
    if !text.contains("${") {
        return Ok(text.to_owned());
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find("${") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 2..];
        let Some(end) = after.find('}') else {
            return Err(macro_err(line_no, "unclosed `${...}` interpolation"));
        };
        let expr = after[..end].trim();
        let val = eval_interp_expr(expr, env, line_no)?;
        out.push_str(&val);
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

fn eval_interp_expr(
    expr: &str,
    env: &HashMap<String, String>,
    line_no: usize,
) -> Result<String, Vec<Diagnostic>> {
    if let Some(direct) = env.get(expr) {
        return Ok(direct.clone());
    }
    // Check if expression uses frame (`f`) or seconds (`s`) suffix on operands.
    let (val, unit) = eval_arith(expr, env).ok_or_else(|| {
        macro_err(
            line_no,
            format!("cannot evaluate macro expression `${{{expr}}}`"),
        )
    })?;
    Ok(format_num_unit(val, unit))
}

fn eval_scalar_or_text(raw: &str) -> String {
    if let Some((val, unit)) = eval_arith(raw, &HashMap::new()) {
        format_num_unit(val, unit)
    } else {
        unquote(raw)
    }
}

fn eval_int_expr(
    expr: &str,
    env: &HashMap<String, String>,
    line_no: usize,
) -> Result<i64, Vec<Diagnostic>> {
    let (v, _) = eval_arith(expr, env).ok_or_else(|| {
        macro_err(
            line_no,
            format!("expected integer expression, got `{expr}`"),
        )
    })?;
    Ok(v.round() as i64)
}

fn format_num_unit(v: f64, unit: Option<char>) -> String {
    let rounded = (v * 100_000.0).round() / 100_000.0 + 0.0;
    let body = if (rounded - rounded.round()).abs() < 1e-6 {
        format!("{}", rounded.round() as i64)
    } else {
        let s = format!("{rounded:.5}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    };
    match unit {
        Some(u) => format!("{body}{u}"),
        None => body,
    }
}

/// Tiny recursive-descent arithmetic evaluator (`+`, `-`, `*`, `/`, unary `-`, parens, vars, `f`/`s` suffixes).
fn eval_arith(input: &str, env: &HashMap<String, String>) -> Option<(f64, Option<char>)> {
    eval_arith_depth(input, env, 0)
}

fn eval_arith_depth(
    input: &str,
    env: &HashMap<String, String>,
    depth: usize,
) -> Option<(f64, Option<char>)> {
    if depth > 32 {
        return None;
    }
    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
        env: &'a HashMap<String, String>,
        unit: Option<char>,
        depth: usize,
    }
    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.bytes.get(self.pos).copied()
        }
        fn parse_expr(&mut self) -> Option<f64> {
            let mut left = self.parse_term()?;
            while let Some(b) = self.peek() {
                match b {
                    b'+' => {
                        self.pos += 1;
                        left += self.parse_term()?;
                    }
                    b'-' => {
                        self.pos += 1;
                        left -= self.parse_term()?;
                    }
                    _ => break,
                }
            }
            Some(left)
        }
        fn parse_term(&mut self) -> Option<f64> {
            let mut left = self.parse_unary()?;
            while let Some(b) = self.peek() {
                match b {
                    b'*' => {
                        self.pos += 1;
                        left *= self.parse_unary()?;
                    }
                    b'/' => {
                        self.pos += 1;
                        let r = self.parse_unary()?;
                        if r.abs() < 1e-12 {
                            return None;
                        }
                        left /= r;
                    }
                    _ => break,
                }
            }
            Some(left)
        }
        fn parse_unary(&mut self) -> Option<f64> {
            match self.peek()? {
                b'-' => {
                    self.pos += 1;
                    Some(-self.parse_unary()?)
                }
                b'+' => {
                    self.pos += 1;
                    self.parse_unary()
                }
                _ => self.parse_atom(),
            }
        }
        fn parse_atom(&mut self) -> Option<f64> {
            let b = self.peek()?;
            if b == b'(' {
                self.pos += 1;
                let v = self.parse_expr()?;
                if self.peek()? != b')' {
                    return None;
                }
                self.pos += 1;
                return Some(v);
            }
            let start = self.pos;
            if b.is_ascii_digit() || b == b'.' {
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'.')
                {
                    self.pos += 1;
                }
                let num_str = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                let val: f64 = num_str.parse().ok()?;
                if self.pos < self.bytes.len()
                    && matches!(self.bytes[self.pos], b'f' | b's')
                    && self
                        .bytes
                        .get(self.pos + 1)
                        .is_none_or(|n| !n.is_ascii_alphanumeric())
                {
                    let u = self.bytes[self.pos] as char;
                    self.unit.get_or_insert(u);
                    self.pos += 1;
                }
                return Some(val);
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let ident = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                let raw = self.env.get(ident)?;
                let (v, u) = eval_arith_depth(raw, self.env, self.depth + 1)?;
                if let Some(ch) = u {
                    self.unit.get_or_insert(ch);
                }
                return Some(v);
            }
            None
        }
    }
    let mut p = Parser {
        bytes: input.as_bytes(),
        pos: 0,
        env,
        unit: None,
        depth,
    };
    let val = p.parse_expr()?;
    p.skip_ws();
    if p.pos != p.bytes.len() || !val.is_finite() {
        return None;
    }
    Some((val, p.unit))
}

fn parse_kv_tokens(line: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut chars = line.chars().peekable();
    // Skip command word
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            break;
        }
        chars.next();
    }
    loop {
        while let Some(&c) = chars.peek() {
            if c.is_whitespace() {
                chars.next();
            } else {
                break;
            }
        }
        if chars.peek().is_none() || chars.peek() == Some(&'#') {
            break;
        }
        let mut key = String::new();
        while let Some(&c) = chars.peek() {
            if c == '=' || c.is_whitespace() {
                break;
            }
            key.push(c);
            chars.next();
        }
        if chars.peek() != Some(&'=') {
            continue;
        }
        chars.next(); // consume '='
        let mut val = String::new();
        if chars.peek() == Some(&'"') {
            chars.next();
            while let Some(c) = chars.next() {
                if c == '\\' {
                    if let Some(n) = chars.next() {
                        val.push(n);
                    }
                } else if c == '"' {
                    break;
                } else {
                    val.push(c);
                }
            }
        } else {
            while let Some(&c) = chars.peek() {
                if c.is_whitespace() {
                    break;
                }
                val.push(c);
                chars.next();
            }
        }
        map.insert(key, val);
    }
    map
}

/// Lower `grid rows=2 cols=2 at=0f dur=72f on=V1,V2,V3,V4 items=seq:s1,seq:s2,seq:s3,seq:s4 [gap=0.02] [prefix=quad]`
/// into canonical `overwrite` (or in-place Lens `set`/`move`/`trim`) lines with deterministic IDs.
fn expand_grid(
    line: &str,
    ctx: &mut MacroCtx<'_>,
    out: &mut Vec<String>,
    line_no: usize,
) -> Result<(), Vec<Diagnostic>> {
    let kv = parse_kv_tokens(line);
    let rows: usize = kv
        .get("rows")
        .and_then(|v| v.parse().ok())
        .filter(|&n| (1..=8).contains(&n))
        .ok_or_else(|| macro_err(line_no, "`grid` requires `rows=1..8`"))?;
    let cols: usize = kv
        .get("cols")
        .and_then(|v| v.parse().ok())
        .filter(|&n| (1..=8).contains(&n))
        .ok_or_else(|| macro_err(line_no, "`grid` requires `cols=1..8`"))?;
    let at = kv
        .get("at")
        .ok_or_else(|| macro_err(line_no, "`grid` requires `at=<pos>`"))?;
    let dur = kv
        .get("dur")
        .ok_or_else(|| macro_err(line_no, "`grid` requires `dur=<dur>`"))?;
    let tracks: Vec<&str> = kv
        .get("on")
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .collect()
        })
        .unwrap_or_default();
    if tracks.is_empty() {
        return Err(macro_err(line_no, "`grid` requires `on=V1,V2,...`"));
    }
    let raw_prefix = kv.get("prefix").map(String::as_str).unwrap_or("grid");
    let prefix = ctx.resolve_prefix(raw_prefix, "");
    let gap: f64 = kv
        .get("gap")
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0)
        .clamp(0.0, 0.25);
    let items: Vec<&str> = kv
        .get("items")
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let default_gen = kv.get("gen").map(String::as_str).unwrap_or("shape@1");
    let mode = kv.get("mode").map(String::as_str).unwrap_or("overwrite");

    let total = rows * cols;
    let cell_w = (1.0 - gap * (cols as f64 + 1.0)) / (cols as f64);
    let cell_h = (1.0 - gap * (rows as f64 + 1.0)) / (rows as f64);
    let scale = cell_w.min(cell_h).max(0.05);

    for idx in 0..total {
        let r = idx / cols;
        let c = idx % cols;
        // Center in normalized [-0.5, +0.5] frame coordinates (0, 0 is center of canvas).
        let x = -0.5 + gap * (c as f64 + 1.0) + cell_w * (c as f64 + 0.5);
        let y = -0.5 + gap * (r as f64 + 1.0) + cell_h * (r as f64 + 0.5);
        let track = tracks[idx % tracks.len()];
        ctx.ensure_video_track(track, track, out);
        let clip_id = format!("{prefix}_{idx}");
        let content_spec = match items.get(idx).copied() {
            Some(spec) => {
                if let Some(id) = spec.strip_prefix("seq:") {
                    format!("seq={id}")
                } else if let Some(id) = spec.strip_prefix("media:") {
                    format!("media={id}")
                } else if let Some(id) = spec.strip_prefix("gen:") {
                    format!("gen={id}")
                } else {
                    format!("seq={spec}")
                }
            }
            None => format!("gen={default_gen}"),
        };
        let is_shape = content_spec.starts_with("gen=shape");
        let props = if is_shape {
            format!("x={x:.4} y={y:.4} width={cell_w:.4} height={cell_h:.4}")
        } else {
            format!("x={x:.4} y={y:.4} scale={scale:.4}")
        };
        ctx.emit_clip_upsert(
            ClipUpsert {
                mode,
                content: &content_spec,
                at,
                dur,
                track,
                id: &clip_id,
                props: &props,
            },
            out,
        );
    }
    Ok(())
}

/// Lower a compact `pills ... end` block into paired background pill shapes + centered title clips,
/// reconciling in-place via `set`/`move`/`trim` if the provenance IDs already exist.
fn expand_pills(
    header: &str,
    body: &[(usize, &str)],
    env: &HashMap<String, String>,
    ctx: &mut MacroCtx<'_>,
    out: &mut Vec<String>,
    line_no: usize,
) -> Result<(), Vec<Diagnostic>> {
    let kv = parse_kv_tokens(header);
    let tracks: Vec<&str> = kv
        .get("on")
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .collect()
        })
        .unwrap_or_default();
    if tracks.len() < 2 {
        return Err(macro_err(
            line_no,
            "`pills` requires `on=<bg_track>,<title_track>` (two tracks so text sits cleanly above pill)",
        ));
    }
    let bg_track = tracks[0];
    let txt_track = tracks[1];
    ctx.ensure_video_track(bg_track, "Pill BG", out);
    ctx.ensure_video_track(txt_track, "Pill Text", out);
    let raw_prefix = kv.get("prefix").map(String::as_str).unwrap_or("pill");
    let prefix = ctx.resolve_prefix(raw_prefix, "_bg");
    let prune = kv
        .get("prune")
        .is_some_and(|v| matches!(v.as_str(), "true" | "1" | "yes"));
    let y: f64 = kv.get("y").and_then(|v| v.parse().ok()).unwrap_or(0.38);
    let x: f64 = kv.get("x").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let bg = kv.get("bg").map(String::as_str).unwrap_or("#141422");
    let bg_opacity: f64 = kv
        .get("bg_opacity")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.86);
    let color = kv.get("color").map(String::as_str).unwrap_or("#ffffff");
    let size: f64 = kv.get("size").and_then(|v| v.parse().ok()).unwrap_or(0.042);
    let round: f64 = kv
        .get("round")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.022);
    let pad_x: f64 = kv
        .get("pad_x")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.045);
    let pad_y: f64 = kv
        .get("pad_y")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.022);
    let font = kv.get("font").map(String::as_str);
    let weight = kv.get("weight").map(String::as_str).unwrap_or("700");

    let mut pill_idx = 0usize;
    for &(ln, raw) in body {
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let line = interpolate(t, env, ln)?;
        let Some(q_start) = line.find('"') else {
            return Err(macro_err(
                ln,
                "each `pills` entry must end with quoted text, e.g. `0f..48f \"Hello\"`",
            ));
        };
        let timing = line[..q_start].trim();
        let text = unquote(line[q_start..].trim());
        let (at, dur) = if let Some((a, b)) = timing.split_once("..") {
            let a = a.trim();
            let b = b.trim();
            if let (Some(af), Some(bf)) = (a.strip_suffix('f'), b.strip_suffix('f'))
                && let (Ok(ai), Ok(bi)) = (af.parse::<i64>(), bf.parse::<i64>())
                && bi > ai
            {
                (a.to_owned(), format!("{}f", bi - ai))
            } else if let (Some(as_), Some(bs_)) = (a.strip_suffix('s'), b.strip_suffix('s'))
                && let (Ok(av), Ok(bv)) = (as_.parse::<f64>(), bs_.parse::<f64>())
                && bv > av
            {
                (a.to_owned(), format!("{:.3}s", bv - av))
            } else {
                return Err(macro_err(
                    ln,
                    format!("cannot compute duration for `pills` range `{timing}`; use `0f..48f` or `0f +48f`"),
                ));
            }
        } else {
            let parts: Vec<&str> = timing.split_whitespace().collect();
            if parts.len() == 2 && parts[1].starts_with('+') {
                (parts[0].to_owned(), parts[1][1..].to_owned())
            } else {
                return Err(macro_err(
                    ln,
                    format!("invalid `pills` timing `{timing}`; use `0f..48f` or `0f +48f`"),
                ));
            }
        };

        let glyph_units: f64 = text
            .chars()
            .map(|c| if c.is_ascii() { 0.62 } else { 1.05 })
            .sum();
        let pill_w = (glyph_units * size + 2.0 * pad_x).clamp(0.20, 1.65);
        let pill_h = (size * 1.55 + 2.0 * pad_y).clamp(0.06, 0.26);
        let escaped = text.replace('\\', "\\\\").replace('"', "\\\"");
        let bg_id = format!("{prefix}_{pill_idx}_bg");
        let txt_id = format!("{prefix}_{pill_idx}_txt");

        let bg_props = format!(
            "kind=rect x={x:.4} y={y:.4} width={pill_w:.4} height={pill_h:.4} round={round:.4} \
             fill={bg} opacity={bg_opacity:.3}"
        );
        let mut txt_props = format!(
            "text=\"{escaped}\" x={x:.4} y={y:.4} size={size:.4} color={color} weight={weight}"
        );
        if let Some(f) = font {
            txt_props.push_str(&format!(" font=\"{f}\""));
        }
        ctx.emit_clip_upsert(
            ClipUpsert {
                mode: "overwrite",
                content: "gen=shape@1",
                at: &at,
                dur: &dur,
                track: bg_track,
                id: &bg_id,
                props: &bg_props,
            },
            out,
        );
        ctx.emit_clip_upsert(
            ClipUpsert {
                mode: "overwrite",
                content: "gen=title@1",
                at: &at,
                dur: &dur,
                track: txt_track,
                id: &txt_id,
                props: &txt_props,
            },
            out,
        );
        pill_idx += 1;
    }

    if prune {
        let mut stale = Vec::new();
        for extra in pill_idx..MAX_ITERS {
            let bg_id = format!("{prefix}_{extra}_bg");
            let txt_id = format!("{prefix}_{extra}_txt");
            let has_bg = ctx.clip_live_on_active(&bg_id).is_some();
            let has_txt = ctx.clip_live_on_active(&txt_id).is_some();
            if !has_bg && !has_txt {
                break;
            }
            if has_bg {
                stale.push(bg_id);
            }
            if has_txt {
                stale.push(txt_id);
            }
        }
        if !stale.is_empty() {
            out.push(format!("delete {}", stale.join(" ")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_model::{Catalog, Project};

    fn empty_project() -> Project {
        gauge_lang_doc(concat!(
            "gauge 1\n",
            "project name=\"macro_test\"\n",
            "sequence s1 rate=24 size=320x180 audio=48000\n",
            "  track V1 video\n",
            "    clip t1 gen=title@1 at=0f dur=24f\n",
            "      set text=\"init\"\n",
        ))
    }

    fn gauge_lang_doc(src: &str) -> Project {
        crate::parse_document(src, Catalog::builtin())
            .expect("valid test doc")
            .project
    }

    #[test]
    fn quoted_dollar_braces_are_literal_and_not_macro_expanded() {
        let proj = empty_project();
        let script = "set t1 text=\"Cost ${foo} and ${10}\"\n";
        let expanded = expand_script_for(Some(&proj), script).expect("literal text ok");
        assert_eq!(expanded, script);
    }

    #[test]
    fn mutual_macro_arithmetic_recursion_fails_cleanly_without_overflow() {
        let proj = empty_project();
        let script = "let a = b + 1\nlet b = a + 1\nset t1 x=${a + 1}\n";
        let errs = expand_script_for(Some(&proj), script).unwrap_err();
        assert_eq!(errs[0].code, "script.macro");
    }

    #[test]
    fn huge_for_range_is_rejected_before_allocating() {
        let proj = empty_project();
        let script = "for i in 0..999999999 step 1\n  set t1 x=${i}\nend\n";
        let errs = expand_script_for(Some(&proj), script).unwrap_err();
        assert_eq!(errs[0].code, "script.macro");
    }
}
